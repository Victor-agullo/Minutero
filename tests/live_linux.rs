//! Una sesión en vivo completa a velocidad real: captura → Whisper → hablantes.
//! `pactl` y `parecord` se sustituyen por guiones que «graban» un archivo (con ffmpeg), así que
//! no toca el audio del equipo. Va aparte porque cambia el PATH del proceso.
//!
//! Otra grabación (WAV 16 kHz mono): `MINUTERO_TEST_WAV=... MINUTERO_TEST_SPEAKERS=1`
#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::{AtomicBool, Ordering}, mpsc::channel};
use std::time::Duration;

use transcriptor::audio::audio_thread_main;
use transcriptor::data::{AudioMessage, DiarizeConfig, InterlocutorProfile, LanguageConfig, SourceType};

fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| w.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect::<String>())
        .filter(|w| !w.is_empty())
        .collect()
}

#[test]
#[ignore = "descarga modelos reales y dura lo que la grabación"]
fn live_session_end_to_end() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let models = std::env::var_os("MINUTERO_TEST_MODELS").map(PathBuf::from).unwrap_or(root.join("target/test-models"));
    let whisper = std::env::var("MINUTERO_TEST_WHISPER").unwrap_or("tiny".into());
    let wav = std::env::var("MINUTERO_TEST_WAV").unwrap_or(root.join("tests/fixtures/conversacion.wav").display().to_string());
    let expected: usize = std::env::var("MINUTERO_TEST_SPEAKERS").map_or(2, |n| n.parse().unwrap());
    let secs = std::fs::metadata(&wav).unwrap().len() as f64 / 32000.0;

    let bin = tempfile::tempdir().unwrap();
    // Los escribe otro proceso: si no, un fork simultáneo puede dejarlos «ocupados».
    let script = format!(
        r#"cd '{}'
printf '%s\n' '#!/bin/sh' 'echo "Name: micro"; echo "Description: Micro"' > pactl
printf '%s\n' '#!/bin/sh' 'exec ffmpeg -nostdin -v error -re -i "{wav}" -af apad -f s16le pipe:1' > parecord
chmod +x pactl parecord"#,
        bin.path().display()
    );
    assert!(std::process::Command::new("sh").args(["-c", &script]).status().unwrap().success());
    let path = format!("{}:{}", bin.path().display(), std::env::var("PATH").unwrap());
    // Único test del archivo: no hay otros hilos leyendo el entorno.
    unsafe { std::env::set_var("PATH", path) };

    let profile = InterlocutorProfile {
        id: 0,
        name: "Sala".into(),
        device_id: 0,
        source_type: SourceType::Input,
        is_active: true,
        technical_name: Some("micro".into()),
    };
    let diarize = DiarizeConfig { enabled: true, ..Default::default() };
    let lang = LanguageConfig { source_lang: Some("es"), translate_to_english: false };
    let (tx, rx) = channel();
    let stop = Arc::new(AtomicBool::new(false));
    let signal = stop.clone();
    let worker = std::thread::spawn(move || audio_thread_main(&models, &whisper, tx, signal, vec![profile], lang, diarize));

    let mut lines: Vec<(u64, String, Option<usize>)> = Vec::new();
    let mut finished = false;
    for message in rx {
        match message {
            AudioMessage::Line { id, text, speaker_id, .. } => {
                println!("[{speaker_id:?}] {text}");
                lines.push((id, text, speaker_id));
            }
            AudioMessage::Speakers(changes) => for c in changes {
                println!("  corrección: {c:?}");
                lines.iter_mut().filter(|l| l.0 == c.line).for_each(|l| l.2 = Some(c.speaker));
            },
            AudioMessage::Voices(voices) => assert!(!voices.is_empty()),
            AudioMessage::Status(s) => {
                println!("  · {s}");
                if s.contains("Escuchando") && !stop.load(Ordering::Relaxed) {
                    // Se detiene justo al acabar la grabación: lo último no debe perderse.
                    let stop = stop.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_secs_f64(secs + 0.5));
                        stop.store(true, Ordering::Relaxed);
                    });
                }
            }
            AudioMessage::Finished => finished = true,
            AudioMessage::Error(e) => panic!("{e}"),
        }
    }
    worker.join().unwrap().unwrap();
    assert!(finished && lines.len() > 1);
    for pair in lines.windows(2) {
        let (a, b) = (words(&pair[0].1), words(&pair[1].1));
        let repeated = (1..=a.len().min(b.len())).rev().find(|&n| a[a.len() - n..] == b[..n]).unwrap_or(0);
        assert_eq!(repeated, 0, "palabras repetidas entre {pair:?}");
    }
    let speakers: std::collections::BTreeSet<_> = lines.iter().filter_map(|l| l.2).collect();
    assert_eq!(speakers.len(), expected, "{lines:?}");
}
