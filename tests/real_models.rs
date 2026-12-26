//! Pruebas con los modelos reales. Descargan ~190 MB la primera vez, así que hay
//! que pedirlas: `cargo test --release --test real_models -- --ignored`
//!
//! `conversacion.wav`: un hombre y una mujer se alternan cada pocos segundos.
//! Audio de Multilingual LibriSpeech (dominio público, corpus CC BY 4.0).

use std::path::{Path, PathBuf};
use transcriptor::asr::{Transcriber, WhisperModel, Word};
use transcriptor::data::LanguageConfig;
use transcriptor::diarize::{
    DEFAULT_COSINE_THRESHOLD, OnnxEmbedder, SpeakerTracker, Speakers, Turn, cluster, speaker_at, split_by_speaker,
    voice_windows,
};
use transcriptor::models;
use transcriptor::overlap::{OverlapDetector, second_speaker};
use transcriptor::segmenter::{Segmenter, Utterance};

/// (inicio, fin, persona)
const TRUTH: [(f64, f64, usize); 4] = [(0.0, 4.84, 0), (5.34, 11.6, 1), (12.1, 18.59, 0), (19.09, 26.37, 1)];

fn models_dir() -> PathBuf {
    std::env::var_os("MINUTERO_TEST_MODELS").map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-models"))
}

fn conversation() -> Vec<f32> {
    let wav = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conversacion.wav")).unwrap();
    wav[44..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
}

fn embedder() -> OnnxEmbedder {
    OnnxEmbedder::load(&models::ensure_speaker_model(&models_dir(), &|s| println!("{s}")).unwrap()).unwrap()
}

/// Fracción del habla atribuida a la persona correcta.
fn accuracy(turns: &[Turn]) -> f64 {
    let (mut good, mut total) = (0, 0);
    for (start, end, who) in TRUTH {
        for i in (start * 10.0) as usize + 1..(end * 10.0) as usize {
            total += 1;
            good += (speaker_at(turns, i as f64 / 10.0) == Some(who)) as usize;
        }
    }
    good as f64 / total as f64
}

#[test]
#[ignore = "descarga modelos reales"]
fn tells_a_man_from_a_woman() {
    let audio = conversation();
    let windows = voice_windows(&mut embedder(), &audio, &mut |_| true).unwrap();
    let embeddings: Vec<&[f32]> = windows.iter().map(|w| w.embedding.as_slice()).collect();
    for mode in [Speakers::Auto { threshold: DEFAULT_COSINE_THRESHOLD }, Speakers::Exactly(2), Speakers::AtMost(2)] {
        let labels = cluster(&embeddings, mode);
        assert_eq!(labels.iter().max(), Some(&1), "{mode:?}: deben ser 2 personas");
        let turns: Vec<Turn> =
            windows.iter().zip(labels).map(|(w, speaker)| Turn { start: w.start, end: w.end, speaker }).collect();
        let accuracy = accuracy(&turns);
        println!("{mode:?}: {:.1}% bien atribuido", accuracy * 100.0);
        assert!(accuracy > 0.93, "{mode:?}: {accuracy}");
    }
}

fn normalized(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Mayor número de palabras con las que acaba `a` y empieza `b`.
fn repeated(a: &str, b: &str) -> usize {
    let (a, b) = (normalized(a), normalized(b));
    (1..=a.len().min(b.len())).rev().find(|&n| a[a.len() - n..] == b[..n]).unwrap_or(0)
}

/// El recorrido de la captura en vivo: bloques pequeños → cortes → texto + hablante.
#[test]
#[ignore = "descarga modelos reales"]
fn live_lines_do_not_repeat_words_and_carry_the_speaker() {
    let whisper = std::env::var("MINUTERO_TEST_WHISPER").unwrap_or_else(|_| "tiny".into());
    let path = models::ensure_whisper(&models_dir(), &whisper, &|s| println!("{s}")).unwrap();
    let model = WhisperModel::load(&path).unwrap();
    let mut asr = model.session(&LanguageConfig { source_lang: Some("es"), translate_to_english: false }).unwrap();
    let mut embedder = embedder();
    let mut tracker = SpeakerTracker::new(Speakers::AtMost(2));

    let audio = conversation();
    let mut segmenter = Segmenter::default();
    let mut utterances: Vec<Utterance> = audio.chunks(2048).flat_map(|b| segmenter.push(b)).collect();
    utterances.extend(segmenter.flush());

    let mut lines: Vec<(u64, String, Option<usize>)> = Vec::new();
    for (u, utterance) in utterances.iter().enumerate() {
        let words: Vec<Word> = asr.transcribe(&utterance.samples).unwrap().concat();
        let turns = tracker.add(u as u64, voice_windows(&mut embedder, &utterance.samples, &mut |_| true).unwrap());
        for piece in split_by_speaker(&words, &turns) {
            let id = lines.len() as u64;
            tracker.track_line(id, u as u64, &piece);
            lines.push((id, piece.text, piece.speaker));
        }
        for c in tracker.corrections() {
            lines[c.line as usize].2 = Some(c.speaker);
        }
    }
    lines.iter().for_each(|l| println!("({:?}) {}", l.2, l.1));
    for pair in lines.windows(2) {
        assert_eq!(repeated(&pair[0].1, &pair[1].1), 0, "palabras repetidas entre {pair:?}");
    }
    let speakers: std::collections::BTreeSet<_> = lines.iter().filter_map(|l| l.2).collect();
    assert_eq!(speakers.len(), 2);
}

/// La mujer empieza a hablar 2,5 s antes de que acabe el hombre.
#[test]
#[ignore = "descarga modelos reales"]
fn people_talking_at_once_are_both_named() {
    let audio = conversation();
    let at = |secs: f64| (secs * 16000.0) as usize;
    let (man, woman) = (&audio[at(TRUTH[2].0)..at(TRUTH[2].1)], &audio[at(TRUTH[1].0)..at(TRUTH[1].1)]);
    let from = man.len() - at(2.5);
    let mut mixed = vec![0.0f32; from + woman.len()];
    mixed.iter_mut().zip(man).for_each(|(m, s)| *m += s);
    mixed[from..].iter_mut().zip(woman).for_each(|(m, s)| *m += s);

    let windows = voice_windows(&mut embedder(), &mixed, &mut |_| true).unwrap();
    let embeddings: Vec<&[f32]> = windows.iter().map(|w| w.embedding.as_slice()).collect();
    let labels = cluster(&embeddings, Speakers::Exactly(2));
    let turns: Vec<Turn> =
        windows.iter().zip(labels).map(|(w, speaker)| Turn { start: w.start, end: w.end, speaker }).collect();
    let path = models::ensure_overlap_model(&models_dir(), &|s| println!("{s}")).unwrap();
    let mut detector = OverlapDetector::load(&path).unwrap();
    let overlaps = detector.detect(&mixed, &|| false).unwrap();
    println!("{overlaps:?}");

    let secs = from as f64 / 16000.0;
    let (first, second) = (speaker_at(&turns, 1.0).unwrap(), speaker_at(&turns, secs + 5.0).unwrap());
    assert_ne!(first, second);
    assert_eq!(second_speaker(&overlaps, &turns, secs - 1.0, secs + 2.5, first), Some(second));
    assert_eq!(second_speaker(&overlaps, &turns, secs, secs + 4.0, second), Some(first));
    assert_eq!(second_speaker(&overlaps, &turns, 0.0, secs - 0.5, first), None);
    // Sin nadie a la vez, no se inventa a una segunda persona.
    assert!(detector.detect(&audio, &|| false).unwrap().is_empty());
}

/// Memoria del proceso en MB: (actual, máxima).
#[cfg(target_os = "linux")]
fn memory() -> (usize, usize) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let mb = |key: &str| -> usize {
        let line = status.lines().find(|l| l.starts_with(key)).unwrap();
        line.split_whitespace().nth(1).unwrap().parse::<usize>().unwrap() / 1024
    };
    (mb("VmRSS:"), mb("VmHWM:"))
}

/// Al terminar, la memoria de Whisper vuelve al sistema (hace falta para resumir en serie).
#[test]
#[cfg(target_os = "linux")]
#[ignore = "descarga modelos reales; mide la memoria de todo el proceso"]
fn whisper_memory_is_returned() {
    // En un proceso propio: las demás pruebas también cargan modelos.
    if std::env::var_os("TRANSCRIPTOR_TEST_MEMORY").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "whisper_memory_is_returned", "--ignored", "--nocapture"])
            .env("TRANSCRIPTOR_TEST_MEMORY", "1")
            .status().unwrap();
        assert!(status.success());
        return;
    }
    let whisper = std::env::var("MINUTERO_TEST_WHISPER").unwrap_or_else(|_| "tiny".into());
    let path = models::ensure_whisper(&models_dir(), &whisper, &|s| println!("{s}")).unwrap();
    let audio = conversation();
    let before = memory().0;
    {
        let model = WhisperModel::load(&path).unwrap();
        let mut session = model.session(&LanguageConfig::default()).unwrap();
        session.transcribe(&audio).unwrap();
    }
    let (after, peak) = memory();
    println!("{whisper}: {before} MB antes, {peak} MB como máximo, {after} MB después");
    assert!(after - before.min(after) < (peak - before) / 4, "no se ha liberado la memoria");
}
