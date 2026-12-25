//! Reconocimiento de voz con Whisper (whisper.cpp).

use anyhow::{Result, anyhow};
use std::path::Path;
use std::sync::Arc;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState};

use crate::data::{LanguageConfig, WHISPER_SAMPLE_RATE};
use crate::turns::{TURNS, WhisperTurn};

/// Palabra con sus tiempos en segundos, relativos al audio transcrito.
/// `text` conserva el espacio inicial, así que concatenar palabras da la frase.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Convierte audio 16 kHz mono en frases (listas de palabras con tiempos).
pub trait Transcriber {
    fn transcribe(&mut self, audio: &[f32]) -> Result<Vec<Vec<Word>>>;
}

pub struct WhisperModel {
    ctx: WhisperContext,
    _turn: Arc<WhisperTurn>,
}

impl WhisperModel {
    pub fn load(path: &Path) -> Result<Self> {
        let turn = TURNS.whisper();
        // Usa la GPU si el binario se compiló con soporte para ella.
        let params = WhisperContextParameters { use_gpu: true, ..Default::default() };
        let ctx = WhisperContext::new_with_params(path, params)
            .map_err(|e| anyhow!("Error cargando el modelo {}: {e:?}", path.display()))?;
        Ok(Self { ctx, _turn: Arc::new(turn) })
    }

    /// Crea una sesión. Todas comparten los pesos del modelo en memoria.
    pub fn session(&self, lang: &LanguageConfig) -> Result<WhisperSession> {
        let state = self.ctx.create_state().map_err(|e| anyhow!("Error creando estado: {e:?}"))?;
        Ok(WhisperSession { state, lang: lang.clone(), eot: self.ctx.token_eot(), _turn: self._turn.clone() })
    }
}

pub struct WhisperSession {
    state: WhisperState,
    lang: LanguageConfig,
    /// Los identificadores a partir de este son marcas especiales, no texto.
    eot: i32,
    /// La sesión mantiene vivo el modelo. Se declara al final para ceder el turno cuando
    /// ya se ha liberado la memoria: entonces puede empezar un resumen en serie.
    _turn: Arc<WhisperTurn>,
}

impl Transcriber for WhisperSession {
    fn transcribe(&mut self, audio: &[f32]) -> Result<Vec<Vec<Word>>> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some(self.lang.source_lang.unwrap_or("auto")));
        params.set_translate(self.lang.translate_to_english);
        params.set_token_timestamps(true);
        params.set_no_context(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        params.set_no_speech_thold(0.6);

        self.state.full(params, &prepare(audio)).map_err(|e| anyhow!("Whisper: {e:?}"))?;

        let duration = audio.len() as f64 / WHISPER_SAMPLE_RATE as f64;
        let mut segments = Vec::new();
        for segment in self.state.as_iter() {
            let tokens = (0..segment.n_tokens()).filter_map(|i| segment.get_token(i)).filter_map(|t| {
                let d = t.token_data();
                let bytes = t.to_bytes().ok()?;
                (d.id < self.eot).then_some((bytes, d.t0, d.t1))
            });
            let words = words_from_tokens(tokens, duration);
            if words.iter().map(|w| w.text.trim().chars().count()).sum::<usize>() > 1 {
                segments.push(words);
            }
        }
        Ok(segments)
    }
}

/// Normaliza el volumen y rellena hasta 1,1 s: whisper.cpp ignora audios de menos de 1 s.
fn prepare(audio: &[f32]) -> Vec<f32> {
    let peak = audio.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let gain = if peak > 1e-4 { 0.95 / peak } else { 1.0 };
    let mut out: Vec<f32> = audio.iter().map(|s| s * gain).collect();
    out.resize(out.len().max(WHISPER_SAMPLE_RATE as usize * 11 / 10), 0.0);
    out
}

/// Idiomas que no separan las palabras con espacios (chino, japonés…).
fn is_cjk(c: char) -> bool {
    ('\u{2E80}'..='\u{9FFF}').contains(&c) || ('\u{F900}'..='\u{FAFF}').contains(&c)
}

/// Une los tokens de Whisper en palabras. Un token puede contener solo parte de
/// un carácter UTF-8 («ñ», «á»), por lo que se trabaja con bytes.
/// Los tiempos llegan en centésimas de segundo.
fn words_from_tokens<'a>(tokens: impl Iterator<Item = (&'a [u8], i64, i64)>, duration: f64) -> Vec<Word> {
    let mut raw: Vec<(Vec<u8>, i64, i64)> = Vec::new();
    for (bytes, t0, t1) in tokens {
        let glue = raw.last().is_some_and(|(prev, ..)| {
            let after_cjk = std::str::from_utf8(prev).is_ok_and(|s| s.chars().last().is_some_and(is_cjk));
            !bytes.starts_with(b" ") && !after_cjk
        });
        match raw.last_mut() {
            Some((prev, _, end)) if glue => {
                prev.extend_from_slice(bytes);
                *end = t1;
            }
            _ => raw.push((bytes.to_vec(), t0, t1)),
        }
    }
    raw.into_iter()
        .map(|(bytes, t0, t1)| {
            let start = (t0 as f64 / 100.0).clamp(0.0, duration);
            Word {
                start,
                end: (t1 as f64 / 100.0).clamp(start, duration),
                text: String::from_utf8_lossy(&bytes).into_owned(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-test-tiny.bin")
    }

    #[test]
    fn joins_tokens_into_words() {
        let tokens: Vec<(&[u8], i64, i64)> = vec![
            (b" ma", 0, 10), (b"\xc3", 10, 12), (b"\xb1ana", 12, 40), (b".", 40, 41), (b" S\xc3\xad", 50, 900),
        ];
        let w = words_from_tokens(tokens.into_iter(), 5.0);
        assert_eq!(w.len(), 2);
        assert_eq!(w[0], Word { start: 0.0, end: 0.41, text: " mañana.".into() });
        assert_eq!(w[1], Word { start: 0.5, end: 5.0, text: " Sí".into() });
    }

    #[test]
    fn splits_languages_without_spaces() {
        let tokens: Vec<(&[u8], i64, i64)> = vec![("你".as_bytes(), 0, 10), ("好".as_bytes(), 10, 20)];
        assert_eq!(words_from_tokens(tokens.into_iter(), 1.0).len(), 2);
    }

    #[test]
    fn prepares_audio() {
        let p = prepare(&[0.1, -0.2]);
        assert_eq!(p.len(), 17600);
        assert!((p[1] + 0.95).abs() < 1e-6);
        assert_eq!(prepare(&vec![0.00001; 20000]), vec![0.00001; 20000]);
    }

    #[test]
    fn loads_and_runs_real_engine() {
        // Modelo de pruebas de whisper.cpp: pesos aleatorios, pero recorre todo el motor.
        let model = WhisperModel::load(&fixture()).unwrap();
        let mut s = model.session(&LanguageConfig { source_lang: Some("es"), translate_to_english: false }).unwrap();
        let audio: Vec<f32> = (0..32000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let segments = s.transcribe(&audio).unwrap();
        assert!(segments.iter().flatten().all(|w| w.start <= w.end && w.end <= 2.0));
    }

    #[test]
    fn missing_model_is_an_error() {
        assert!(WhisperModel::load(Path::new("/no/existe.bin")).is_err());
    }
}
