//! Transcripción de archivos de vídeo y audio.

use anyhow::{Context, Result, bail};
use std::ops::Range;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use crate::asr::{Transcriber, WhisperModel};
use crate::data::{DiarizeConfig, LanguageConfig, TimelineEntry, VideoMessage, WHISPER_SAMPLE_RATE};
use crate::diarize::{Embedder, OnnxEmbedder, Speakers, Turn, cluster, speaker_voices, split_by_speaker, voice_windows};
use crate::models;
use crate::overlap::{Overlap, OverlapDetector, second_speaker};
use crate::paths::Env;
use crate::segmenter::split_at_pauses;

/// Ventana nativa de Whisper.
const CHUNK_SECS: usize = 30;
/// Parte de la barra de progreso reservada al análisis de voces.
const DIARIZE_PROGRESS: f32 = 0.3;

#[allow(clippy::too_many_arguments)]
pub fn video_transcription_thread(
    env: &Env,
    file: &Path,
    model_name: &str,
    lang: LanguageConfig,
    diarize: DiarizeConfig,
    tx: Sender<VideoMessage>,
    stop: Arc<AtomicBool>,
) -> Result<()> {
    let status = |s: String| {
        let _ = tx.send(VideoMessage::Status(s));
    };
    status("Extrayendo audio con ffmpeg...".into());
    let audio = extract_audio(&env.ffmpeg(), file)?;

    status("Verificando modelo Whisper...".into());
    let whisper_path = models::ensure_whisper(&env.models_dir(), model_name, &status)?;

    let (mut turns, mut overlaps) = (Vec::new(), Vec::new());
    if diarize.enabled {
        warn(&tx, "⏳ Analizando voces...");
        let result = models::ensure_speaker_model(&env.models_dir(), &status)
            .and_then(|p| OnnxEmbedder::load(&p))
            .and_then(|mut e| find_speakers(&audio, &mut e, &diarize, &tx, &stop));
        match result {
            Ok(t) => {
                turns = t;
                status("Buscando voces superpuestas...".into());
                match models::ensure_overlap_model(&env.models_dir(), &status)
                    .and_then(|p| OverlapDetector::load(&p)?.detect(&audio, &|| stop.load(Ordering::SeqCst)))
                {
                    Ok(o) => overlaps = o,
                    Err(e) => warn(&tx, &format!("⚠️ No se marcarán las voces superpuestas: {e:#}")),
                }
            }
            Err(e) => warn(&tx, &format!("⚠️ No se pudieron identificar los hablantes: {e:#}")),
        }
    } else {
        warn(&tx, "ℹ️ Identificación de hablantes desactivada (actívala en Configuración).");
    }
    if stop.load(Ordering::SeqCst) {
        return Ok(());
    }

    status("Cargando modelo Whisper...".into());
    let mut session = WhisperModel::load(&whisper_path)?.session(&lang)?;
    let progress = if diarize.enabled { DIARIZE_PROGRESS } else { 0.0 };
    transcribe(&audio, &turns, &overlaps, &mut session, &tx, &stop, progress);
    // Primero se libera la memoria: al recibir el aviso puede empezar el resumen.
    drop((session, audio));
    if !stop.load(Ordering::SeqCst) {
        let _ = tx.send(VideoMessage::Done);
    }
    Ok(())
}

fn warn(tx: &Sender<VideoMessage>, text: &str) {
    let _ = tx.send(VideoMessage::DiarizeWarning(text.into()));
}

/// Decodifica cualquier formato a 16 kHz mono.
fn extract_audio(ffmpeg: &Path, file: &Path) -> Result<Vec<f32>> {
    if !file.is_file() {
        bail!("Archivo no encontrado: {}", file.display());
    }
    let mut command = Command::new(ffmpeg);
    command
        // Sin estadísticas ni avisos: llenarían la tubería de errores y bloquearían ffmpeg.
        .args(["-nostdin", "-v", "error", "-i"]).arg(file)
        .args(["-vn", "-ac", "1", "-ar", &WHISPER_SAMPLE_RATE.to_string(), "-f", "f32le", "pipe:1"])
        .stdin(Stdio::null());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000); // CREATE_NO_WINDOW

    let out = command.output().context(
        "No se pudo iniciar ffmpeg. Vuelve a ejecutar el instalador o instálalo:\n\
         Linux: sudo apt install ffmpeg · macOS: brew install ffmpeg · Windows: winget install Gyan.FFmpeg",
    )?;
    if !out.status.success() || out.stdout.is_empty() {
        bail!("ffmpeg no pudo leer {}\n{}", file.display(), String::from_utf8_lossy(&out.stderr).trim());
    }
    Ok(out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

fn find_speakers(
    audio: &[f32],
    embedder: &mut dyn Embedder,
    config: &DiarizeConfig,
    tx: &Sender<VideoMessage>,
    stop: &AtomicBool,
) -> Result<Vec<Turn>> {
    let windows = voice_windows(embedder, audio, &mut |p| {
        let _ = tx.send(VideoMessage::Progress(p * DIARIZE_PROGRESS));
        let _ = tx.send(VideoMessage::Status(format!("Analizando voces: {:.0}%", p * 100.0)));
        !stop.load(Ordering::SeqCst)
    })?;
    let embeddings: Vec<&[f32]> = windows.iter().map(|w| w.embedding.as_slice()).collect();
    let labels = cluster(&embeddings, Speakers::for_file(config));
    let _ = tx.send(VideoMessage::Voices(speaker_voices(windows.iter().zip(labels.iter().copied()))));
    let num_speakers = labels.iter().max().map_or(0, |m| m + 1);
    let turns: Vec<Turn> = windows.iter().zip(labels)
        .map(|(w, speaker)| Turn { start: w.start, end: w.end, speaker })
        .collect();

    let _ = tx.send(VideoMessage::Timeline {
        entries: timeline(&turns),
        num_speakers,
        total_duration: audio.len() as f64 / WHISPER_SAMPLE_RATE as f64,
    });
    warn(tx, &if num_speakers == 0 {
        "⚠️ No se ha detectado voz en el archivo.".into()
    } else {
        format!("✅ {num_speakers} hablante(s) detectado(s)")
    });
    Ok(turns)
}

/// Las ventanas se solapan: en la barra cada una llega hasta donde empieza la siguiente.
fn timeline(turns: &[Turn]) -> Vec<TimelineEntry> {
    turns.iter().enumerate()
        .map(|(i, t)| TimelineEntry {
            start_secs: t.start,
            end_secs: turns.get(i + 1).map_or(t.end, |next| next.start.min(t.end)),
            speaker_id: t.speaker,
        })
        .collect()
}

fn transcribe(
    audio: &[f32],
    turns: &[Turn],
    overlaps: &[Overlap],
    transcriber: &mut dyn Transcriber,
    tx: &Sender<VideoMessage>,
    stop: &AtomicBool,
    progress_base: f32,
) {
    let chunks: Vec<Range<usize>> = split_at_pauses(audio, CHUNK_SECS);
    for (i, chunk) in chunks.iter().enumerate() {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        let offset = chunk.start as f64 / WHISPER_SAMPLE_RATE as f64;
        let _ = tx.send(VideoMessage::Status(format!(
            "Transcribiendo {}/{} [{}]", i + 1, chunks.len(), format_timestamp(offset),
        )));
        // Un fragmento ilegible no debe echar a perder el resto del archivo.
        let segments = transcriber.transcribe(&audio[chunk.clone()]).unwrap_or_else(|e| {
            warn(tx, &format!("⚠️ Fragmento [{}] sin transcribir: {e:#}", format_timestamp(offset)));
            vec![]
        });
        for mut words in segments {
            for w in &mut words {
                w.start += offset;
                w.end += offset;
            }
            for piece in split_by_speaker(&words, turns) {
                let also = piece.speaker
                    .and_then(|s| second_speaker(overlaps, turns, piece.start, piece.end, s));
                let _ = tx.send(VideoMessage::Segment {
                    timestamp: format_timestamp(piece.start),
                    time_secs: piece.start,
                    duration_secs: piece.end - piece.start,
                    text: piece.text,
                    speaker_id: piece.speaker,
                    also,
                });
            }
        }
        let done = (i + 1) as f32 / chunks.len() as f32;
        let _ = tx.send(VideoMessage::Progress(progress_base + (1.0 - progress_base) * done));
    }
}

fn format_timestamp(secs: f64) -> String {
    let total = secs as u64;
    let (h, m, s) = (total / 3600, total % 3600 / 60, total % 60);
    if h > 0 { format!("{h:02}:{m:02}:{s:02}") } else { format!("{m:02}:{s:02}") }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr::Word;
    use std::sync::mpsc::channel;

    const SR: usize = WHISPER_SAMPLE_RATE as usize;

    fn fixtures() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    fn write_wav(path: &Path, samples: &[f32]) {
        let n = samples.len() as u32 * 2;
        let mut b = Vec::new();
        b.extend(b"RIFF");
        b.extend((36 + n).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend([1, 0, 1, 0]);
        b.extend(16000u32.to_le_bytes());
        b.extend(32000u32.to_le_bytes());
        b.extend([2, 0, 16, 0]);
        b.extend(b"data");
        b.extend(n.to_le_bytes());
        b.extend(samples.iter().flat_map(|s| ((s * 32767.0) as i16).to_le_bytes()));
        std::fs::write(path, b).unwrap();
    }

    fn speech(secs: usize) -> Vec<f32> {
        (0..secs * SR)
            .map(|i| {
                let t = i as f32 / SR as f32;
                (t * 1200.0).sin() * 0.4 * (t * 12.6).sin().abs().max(0.02)
            })
            .collect()
    }

    /// Carpeta con los modelos de prueba instalados.
    fn home() -> (tempfile::TempDir, Env) {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().join("models");
        std::fs::create_dir(&models).unwrap();
        std::fs::copy(fixtures().join("ggml-test-tiny.bin"), models.join("ggml-test.bin")).unwrap();
        std::fs::copy(fixtures().join("embed_time_first.onnx"), models.join(models::SPEAKER_MODEL_FILE)).unwrap();
        std::fs::copy(fixtures().join("overlap.onnx"), models.join(models::OVERLAP_MODEL_FILE)).unwrap();
        let env = Env { override_dir: Some(dir.path().into()), ..Default::default() };
        (dir, env)
    }

    fn run(env: &Env, file: &Path, diarize: bool, stop: bool) -> (Result<()>, Vec<VideoMessage>) {
        let (tx, rx) = channel();
        let config = DiarizeConfig { enabled: diarize, ..Default::default() };
        let lang = LanguageConfig { source_lang: Some("es"), translate_to_english: false };
        let r = video_transcription_thread(env, file, "test", lang, config, tx, Arc::new(AtomicBool::new(stop)));
        (r, rx.iter().collect())
    }

    fn done(msgs: &[VideoMessage]) -> bool {
        matches!(msgs.last(), Some(VideoMessage::Done))
    }

    fn warned(msgs: &[VideoMessage], text: &str) -> bool {
        msgs.iter().any(|m| matches!(m, VideoMessage::DiarizeWarning(w) if w.contains(text)))
    }

    #[test]
    fn whole_file_with_real_engines() {
        let (dir, env) = home();
        let wav = dir.path().join("a b.wav");
        write_wav(&wav, &speech(4));

        let (r, msgs) = run(&env, &wav, true, false);
        r.unwrap();
        assert!(done(&msgs) && warned(&msgs, "1 hablante"));
        assert!(msgs.iter().any(|m| matches!(m, VideoMessage::Timeline { num_speakers: 1, .. })));

        let (r, msgs) = run(&env, &wav, false, false);
        r.unwrap();
        assert!(done(&msgs) && warned(&msgs, "desactivada"));

        let (r, msgs) = run(&env, &wav, true, true);
        r.unwrap();
        assert!(!done(&msgs));

        write_wav(&wav, &vec![0.0; SR]);
        assert!(warned(&run(&env, &wav, true, false).1, "No se ha detectado voz"));

        write_wav(&wav, &speech(2));
        std::fs::write(env.models_dir().join(models::OVERLAP_MODEL_FILE), "x").unwrap();
        let (_, msgs) = run(&env, &wav, true, false);
        assert!(done(&msgs) && warned(&msgs, "voces superpuestas"));

        std::fs::write(env.models_dir().join(models::SPEAKER_MODEL_FILE), "x").unwrap();
        let (_, msgs) = run(&env, &wav, true, false);
        assert!(done(&msgs) && warned(&msgs, "No se pudieron identificar"));
    }

    #[test]
    fn unreadable_input_is_explained() {
        let (dir, env) = home();
        let fail = |f: &Path| format!("{:#}", run(&env, f, false, false).0.unwrap_err());
        assert!(fail(Path::new("/no/existe.mp4")).contains("no encontrado"));
        let bad = dir.path().join("x.mp4");
        std::fs::write(&bad, "esto no es un vídeo").unwrap();
        assert!(fail(&bad).contains("ffmpeg no pudo leer"));
        assert!(extract_audio(Path::new("/no/ffmpeg"), &bad).unwrap_err().to_string().contains("instalador"));
    }

    /// Una frase por fragmento; falla en el segundo.
    struct FakeAsr(usize);
    impl Transcriber for FakeAsr {
        fn transcribe(&mut self, audio: &[f32]) -> Result<Vec<Vec<Word>>> {
            self.0 += 1;
            if self.0 == 2 {
                bail!("ruido");
            }
            let end = audio.len() as f64 / SR as f64;
            Ok(vec![vec![
                Word { start: 0.0, end: 1.0, text: " Hola.".into() },
                Word { start: end - 1.0, end, text: " Adiós.".into() },
            ]])
        }
    }

    #[test]
    fn chunks_are_offset_attributed_and_fault_tolerant() {
        let (tx, rx) = channel();
        let turns = [Turn { start: 0.0, end: 2.0, speaker: 0 }, Turn { start: 60.0, end: 75.0, speaker: 1 }];
        let stop = AtomicBool::new(false);
        transcribe(&speech(75), &turns, &[], &mut FakeAsr(0), &tx, &stop, 0.3);
        stop.store(true, Ordering::SeqCst);
        transcribe(&speech(5), &turns, &[], &mut FakeAsr(0), &tx, &stop, 0.0);
        drop(tx);
        let msgs: Vec<_> = rx.iter().collect();
        assert!(warned(&msgs, "ruido"));
        let segments: Vec<_> = msgs.iter().filter_map(|m| match m {
            VideoMessage::Segment { timestamp, text, speaker_id, .. } => Some((timestamp.as_str(), text.as_str(), *speaker_id)),
            _ => None,
        }).collect();
        assert_eq!(segments[0], ("00:00", "Hola. Adiós.", Some(0)));
        let last = segments.last().unwrap();
        assert!(last.1.ends_with("Adiós.") && last.2 == Some(1), "{last:?}");
    }

    #[test]
    fn timeline_has_no_overlaps() {
        let t = |start, end, speaker| Turn { start, end, speaker };
        let e = timeline(&[t(0.0, 1.5, 0), t(0.75, 2.25, 0), t(5.0, 6.0, 1)]);
        let spans: Vec<_> = e.iter().map(|e| (e.start_secs, e.end_secs)).collect();
        assert_eq!(spans, [(0.0, 0.75), (0.75, 2.25), (5.0, 6.0)]);
    }

    #[test]
    fn timestamps() {
        assert_eq!(format_timestamp(75.9), "01:15");
        assert_eq!(format_timestamp(3661.0), "01:01:01");
    }
}
