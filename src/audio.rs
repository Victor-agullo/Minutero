//! Transcripción en vivo: captura → segmentación por pausas → Whisper → hablantes.

use anyhow::{Result, anyhow, bail};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::asr::{Transcriber, WhisperModel};
use crate::capture::{self, Capture};
use crate::data::{
    AudioMessage, DiarizeConfig, InterlocutorProfile, LanguageConfig, SourceType, UiSender, WHISPER_SAMPLE_RATE,
};
use crate::diarize::{Embedder, OnnxEmbedder, SpeakerTracker, Speakers, Turn, split_by_speaker, voice_windows};
use crate::models;
use crate::overlap::OverlapDetector;
use crate::resample::{Resampler, to_mono};
use crate::segmenter::{Segmenter, Utterance};

const LAG_WARNING_SECS: f64 = 20.0;

/// Identificación de hablantes, compartida por todas las fuentes de la sesión
/// para que «Speaker 1» sea la misma persona en todas ellas.
struct Diarizer {
    embedder: Box<dyn Embedder>,
    overlaps: Option<OverlapDetector>,
    tracker: SpeakerTracker,
}

struct Session<'a> {
    tx: UiSender,
    stop: &'a AtomicBool,
    diarizer: Option<Mutex<Diarizer>>,
    next_id: AtomicU64,
    /// Retraso (s) a partir del cual se avisa de que el equipo no da abasto.
    max_lag: f64,
}

pub fn audio_thread_main(
    models_dir: &Path,
    model_name: &str,
    tx: UiSender,
    stop: Arc<AtomicBool>,
    profiles: Vec<InterlocutorProfile>,
    lang: LanguageConfig,
    diarize: DiarizeConfig,
) -> Result<()> {
    let status = |s: String| {
        let _ = tx.send(AudioMessage::Status(s));
    };
    status("Verificando modelo Whisper...".into());
    let whisper_path = models::ensure_whisper(models_dir, model_name, &status)?;

    let mut embedder: Option<Box<dyn Embedder>> = None;
    let mut overlaps = None;
    if diarize.enabled {
        status("Cargando modelo de hablantes...".into());
        match models::ensure_speaker_model(models_dir, &status).and_then(|p| OnnxEmbedder::load(&p)) {
            Ok(e) => {
                embedder = Some(Box::new(e));
                match models::ensure_overlap_model(models_dir, &status).and_then(|p| OverlapDetector::load(&p)) {
                    Ok(o) => overlaps = Some(o),
                    Err(e) => {
                        let _ = tx.send(AudioMessage::Error(format!("No se marcarán las voces superpuestas: {e:#}")));
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(AudioMessage::Error(format!("Se transcribirá sin identificar hablantes: {e:#}")));
            }
        }
    }

    status("Cargando modelo Whisper...".into());
    // Un único modelo en memoria para todas las fuentes.
    let whisper = WhisperModel::load(&whisper_path)?;
    let session = Session {
        tx: tx.clone(),
        stop: &stop,
        diarizer: embedder.map(|embedder| {
            Mutex::new(Diarizer { embedder, overlaps, tracker: SpeakerTracker::new(Speakers::for_live(&diarize)) })
        }),
        next_id: AtomicU64::new(0),
        max_lag: LAG_WARNING_SECS,
    };
    let details = format!(
        "[{} ➡ {}]{}", lang.source_label(), lang.dest_label(),
        if session.diarizer.is_some() { " [hablantes ON]" } else { "" },
    );
    run_sources(&session, &profiles, &details, &capture::open, &|| Ok(Box::new(whisper.session(&lang)?)));
    // Primero se libera la memoria: al recibir el aviso puede empezar el resumen.
    drop((session, whisper));
    let _ = tx.send(AudioMessage::Finished);
    Ok(())
}

type OpenCapture<'a> = &'a (dyn Fn(&InterlocutorProfile) -> Result<Capture> + Sync);
type NewTranscriber<'a> = &'a (dyn Fn() -> Result<Box<dyn Transcriber>> + Sync);

/// Atiende cada fuente en su propio hilo y vuelve cuando todas han terminado.
fn run_sources(
    session: &Session,
    profiles: &[InterlocutorProfile],
    details: &str,
    open: OpenCapture,
    transcriber: NewTranscriber,
) {
    std::thread::scope(|scope| {
        for profile in profiles {
            scope.spawn(move || {
                let run = || {
                    let mut transcriber = transcriber()?;
                    let capture = open(profile)?;
                    let icon = match profile.source_type {
                        SourceType::Input => "🎤",
                        SourceType::Output => "🔊",
                    };
                    session.tx.send(AudioMessage::Status(format!("{icon} Escuchando a {} {details}", profile.name)))?;
                    session.listen(&profile.name, capture, transcriber.as_mut())
                };
                if let Err(e) = run() {
                    let _ = session.tx.send(AudioMessage::Error(format!("{}: {e:#}", profile.name)));
                }
            });
        }
    });
}

impl Session<'_> {
    fn listen(&self, name: &str, capture: Capture, transcriber: &mut dyn Transcriber) -> Result<()> {
        let Capture { rx, rate, channels, guard } = capture;
        let mut guard = Some(guard);
        let mut resampler = Resampler::new(rate, WHISPER_SAMPLE_RATE);
        let mut segmenter = Segmenter::default();
        let began = Instant::now();
        let mut heard = 0usize;

        loop {
            // Al detener se cierra la captura, pero se sigue leyendo hasta vaciar
            // la cola: así no se pierden las últimas palabras.
            if guard.is_some() && self.stop.load(Ordering::SeqCst) {
                guard = None;
            }
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(block) => {
                    heard += block.len() / channels;
                    for utterance in segmenter.push(&resampler.process(&to_mono(&block, channels))) {
                        self.process(name, &utterance, transcriber)?;
                        let lag = began.elapsed().as_secs_f64() - heard as f64 / rate as f64;
                        if lag > self.max_lag {
                            self.tx.send(AudioMessage::Status(format!(
                                "⏳ La transcripción va {lag:.0} s por detrás. Prueba con un modelo más pequeño."
                            )))?;
                        }
                    }
                }
                // Con la captura cerrada, el silencio en la cola es el final aunque el
                // sistema de audio no haya soltado su extremo.
                Err(RecvTimeoutError::Timeout) if guard.is_none() => break,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if let Some(last) = segmenter.flush() {
            self.process(name, &last, transcriber)?;
        }
        if guard.is_some() {
            bail!("la captura se ha interrumpido (¿se ha desconectado el dispositivo?)");
        }
        Ok(())
    }

    fn process(&self, name: &str, utterance: &Utterance, transcriber: &mut dyn Transcriber) -> Result<()> {
        let words = transcriber.transcribe(&utterance.samples)?.concat();
        if words.is_empty() {
            return Ok(());
        }
        let utterance_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut diarizer = match &self.diarizer {
            Some(d) => Some(d.lock().map_err(|_| anyhow!("falló la identificación de hablantes"))?),
            None => None,
        };
        let turns: Vec<Turn> = match diarizer.as_deref_mut() {
            Some(d) => match voice_windows(d.embedder.as_mut(), &utterance.samples, &mut |_| true) {
                Ok(windows) => {
                    if let Some(detector) = &mut d.overlaps {
                        d.tracker.add_overlaps(utterance_id, detector.detect(&utterance.samples, &|| false).unwrap_or_default());
                    }
                    d.tracker.add(utterance_id, windows)
                }
                Err(e) => {
                    self.tx.send(AudioMessage::Status(format!("⚠ Hablante no identificado: {e:#}")))?;
                    vec![]
                }
            },
            None => vec![],
        };

        for piece in split_by_speaker(&words, &turns) {
            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
            let also = diarizer.as_deref_mut().and_then(|d| d.tracker.track_line(id, utterance_id, &piece));
            self.tx.send(AudioMessage::Line {
                id, name: name.into(), text: piece.text, speaker_id: piece.speaker, also,
            })?;
        }
        if let Some(d) = diarizer.as_deref_mut() {
            let corrections = d.tracker.corrections();
            if !corrections.is_empty() {
                self.tx.send(AudioMessage::Speakers(corrections))?;
            }
            self.tx.send(AudioMessage::Voices(d.tracker.voices()))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr::Word;
    use crate::diarize::{DEFAULT_COSINE_THRESHOLD, tests::voice};
    use std::sync::mpsc::{Receiver, channel};

    const SR: usize = WHISPER_SAMPLE_RATE as usize;

    /// Voz sintética; el volumen distingue a dos «personas» (véase `FakeEmbedder`).
    fn speech(secs: f64, amplitude: f32) -> Vec<f32> {
        (0..(secs * SR as f64) as usize)
            .map(|i| {
                let t = i as f32 / SR as f32;
                (t * 1200.0).sin() * amplitude * (t * 12.6).sin().abs().max(0.02)
            })
            .collect()
    }

    /// Persona 0 si habla flojo, 1 si habla fuerte.
    struct FakeEmbedder;
    impl Embedder for FakeEmbedder {
        fn embed(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
            let peak = audio.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            if peak > 0.8 {
                bail!("saturado");
            }
            Ok(voice((peak > 0.3) as usize, 0))
        }
    }

    /// Devuelve una palabra que identifica la duración de lo que recibe.
    struct FakeAsr;
    impl Transcriber for FakeAsr {
        fn transcribe(&mut self, audio: &[f32]) -> Result<Vec<Vec<Word>>> {
            let secs = audio.len() as f64 / SR as f64;
            if secs < 1.0 {
                return Ok(vec![]);
            }
            Ok(vec![vec![Word { start: 0.0, end: secs, text: format!(" {secs:.0}s.") }]])
        }
    }

    fn profile(name: &str) -> InterlocutorProfile {
        InterlocutorProfile {
            id: 0, device_id: 0, name: name.into(), is_active: true, technical_name: None,
            source_type: if name == "Sala" { SourceType::Output } else { SourceType::Input },
        }
    }

    /// Ejecuta una sesión con audio simulado; la captura termina al agotarse.
    fn run(audio: Vec<f32>, diarize: bool, stop: bool) -> Vec<AudioMessage> {
        let (tx, rx) = channel();
        let stop = AtomicBool::new(stop);
        let session = Session {
            tx,
            stop: &stop,
            diarizer: diarize.then(|| Mutex::new(Diarizer {
                embedder: Box::new(FakeEmbedder),
                overlaps: None,
                tracker: SpeakerTracker::new(Speakers::Auto { threshold: DEFAULT_COSINE_THRESHOLD }),
            })),
            next_id: AtomicU64::new(0),
            max_lag: LAG_WARNING_SECS,
        };
        let open = |_: &InterlocutorProfile| {
            let (tx, rx) = channel();
            for block in audio.chunks(1600) {
                tx.send(block.to_vec())?;
            }
            Ok(Capture { rx, rate: 16000, channels: 1, guard: Box::new(()) })
        };
        run_sources(&session, &[profile("Sala")], "", &open, &|| Ok(Box::new(FakeAsr)));
        drop(session);
        rx.iter().collect()
    }

    fn lines(msgs: &[AudioMessage]) -> Vec<(String, Option<usize>)> {
        msgs.iter().filter_map(|m| match m {
            AudioMessage::Line { text, speaker_id, .. } => Some((text.clone(), *speaker_id)),
            _ => None,
        }).collect()
    }

    fn errors(msgs: &[AudioMessage]) -> Vec<&str> {
        msgs.iter().filter_map(|m| match m {
            AudioMessage::Error(e) => Some(e.as_str()),
            _ => None,
        }).collect()
    }

    fn conversation() -> Vec<f32> {
        let mut audio = Vec::new();
        for amplitude in [0.2, 0.6, 0.2, 0.6] {
            audio.extend(speech(5.0, amplitude));
            audio.extend(vec![0.0; SR]);
        }
        audio
    }

    #[test]
    fn transcribes_each_turn_once_with_its_speaker() {
        let msgs = run(conversation(), true, true);
        let speakers: Vec<_> = lines(&msgs).into_iter().map(|l| l.1).collect();
        assert_eq!(speakers, [Some(0), Some(1), Some(0), Some(1)]);
        assert!(errors(&msgs).is_empty());
    }

    #[test]
    fn works_without_diarization_and_reports_interruptions() {
        // Sin pulsar «Detener», quedarse sin audio es un fallo del dispositivo.
        let msgs = run(conversation(), false, false);
        assert!(lines(&msgs).iter().all(|l| l.1.is_none()));
        assert_eq!(lines(&msgs).len(), 4);
        assert!(errors(&msgs)[0].contains("interrumpido"));
    }

    #[test]
    fn last_words_are_kept_and_noise_ignored() {
        let msgs = run(speech(2.0, 0.2), true, true);
        assert_eq!(lines(&msgs).len(), 1);
        assert!(lines(&run(speech(0.7, 0.2), true, true)).is_empty());
    }

    #[test]
    fn embedding_failure_does_not_lose_text() {
        let msgs = run(speech(3.0, 0.95), true, true);
        assert_eq!(lines(&msgs)[0].1, None);
        assert!(msgs.iter().any(|m| matches!(m, AudioMessage::Status(s) if s.contains("saturado"))));
    }

    #[test]
    fn early_mistakes_are_corrected() {
        // La persona 1 dice algo muy breve al principio y luego habla más.
        let mut audio = speech(6.0, 0.2);
        for secs in [1.3, 9.0] {
            audio.extend(vec![0.0; 2 * SR]);
            audio.extend(speech(secs, 0.6));
        }
        let msgs = run(audio, true, true);
        assert_eq!(lines(&msgs)[1].1, Some(0));
        assert!(msgs.iter().any(|m| matches!(m, AudioMessage::Speakers(c) if c.iter().all(|c| c.speaker == 1))));
    }

    #[test]
    fn stop_ends_even_if_the_audio_system_keeps_the_channel_open() {
        let (tx, rx) = channel();
        let stop = AtomicBool::new(true);
        let session = Session {
            tx, stop: &stop, diarizer: None, next_id: AtomicU64::new(0), max_lag: LAG_WARNING_SECS,
        };
        let (audio_tx, audio_rx) = channel();
        audio_tx.send(speech(3.0, 0.3)).unwrap();
        let capture = Capture { rx: audio_rx, rate: 16000, channels: 1, guard: Box::new(()) };
        session.listen("Sala", capture, &mut FakeAsr).unwrap();
        drop((session, audio_tx));
        assert_eq!(lines(&rx.iter().collect::<Vec<_>>()).len(), 1);
    }

    #[test]
    fn stop_closes_the_capture_and_slow_machines_are_warned() {
        // La captura solo termina cuando se suelta `guard`, que tiene el emisor.
        let (tx, rx) = channel();
        let stop = AtomicBool::new(false);
        let session = Session { tx, stop: &stop, diarizer: None, next_id: AtomicU64::new(0), max_lag: -1000.0 };
        let open = |_: &InterlocutorProfile| {
            let (tx, rx) = channel();
            tx.send(speech(5.0, 0.2))?;
            tx.send(vec![0.0; 2 * SR])?;
            Ok(Capture { rx, rate: 16000, channels: 1, guard: Box::new(tx) })
        };
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(400));
                stop.store(true, Ordering::SeqCst);
            });
            run_sources(&session, &[profile("Ana")], "", &open, &|| Ok(Box::new(FakeAsr)));
        });
        drop(session);
        let msgs: Vec<_> = rx.iter().collect();
        assert_eq!(lines(&msgs).len(), 1);
        assert!(errors(&msgs).is_empty());
        assert!(msgs.iter().any(|m| matches!(m, AudioMessage::Status(s) if s.contains("por detrás"))));
    }

    fn start(dir: &Path, diarize: bool) -> Receiver<AudioMessage> {
        let (tx, rx) = channel();
        let _ = audio_thread_main(
            dir, "test", tx, Arc::new(AtomicBool::new(true)), vec![profile("Ana")],
            LanguageConfig::default(), DiarizeConfig { enabled: diarize, ..Default::default() },
        );
        rx
    }

    #[test]
    fn full_session_with_real_engines() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(fixtures.join("ggml-test-tiny.bin"), dir.path().join("ggml-test.bin")).unwrap();
        std::fs::copy(fixtures.join("embed_time_first.onnx"), dir.path().join(models::SPEAKER_MODEL_FILE)).unwrap();

        std::fs::copy(fixtures.join("overlap.onnx"), dir.path().join(models::OVERLAP_MODEL_FILE)).unwrap();

        // El perfil no tiene dispositivo: error de esa fuente, pero la sesión acaba bien.
        let msgs: Vec<_> = start(dir.path(), true).iter().collect();
        assert!(errors(&msgs)[0].contains("nombre técnico"));
        assert!(matches!(msgs.last(), Some(AudioMessage::Finished)));

        std::fs::write(dir.path().join(models::OVERLAP_MODEL_FILE), "x").unwrap();
        assert!(errors(&start(dir.path(), true).iter().collect::<Vec<_>>())[0].contains("superpuestas"));

        // Modelo de voces corrupto: se avisa y se transcribe sin hablantes.
        std::fs::write(dir.path().join(models::SPEAKER_MODEL_FILE), "x").unwrap();
        let msgs: Vec<_> = start(dir.path(), true).iter().collect();
        assert!(errors(&msgs)[0].contains("sin identificar"));

        std::fs::write(dir.path().join("ggml-test.bin"), "x").unwrap();
        assert!(!start(dir.path(), false).iter().any(|m| matches!(m, AudioMessage::Finished)));
    }
}
