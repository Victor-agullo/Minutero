//! Segmentación del audio por pausas.
//!
//! El audio en vivo se corta en *intervenciones* aprovechando los silencios. Cada
//! muestra pertenece, como mucho, a una intervención: nunca hay solapamiento
//! entre dos cortes consecutivos, de modo que Whisper no puede transcribir dos
//! veces las mismas palabras.

use crate::data::WHISPER_SAMPLE_RATE;
use std::collections::VecDeque;
use std::ops::Range;

/// Tramo mínimo de análisis: 30 ms.
pub const FRAME: usize = WHISPER_SAMPLE_RATE as usize * 30 / 1000;

/// Por debajo de este RMS (≈ -56 dBFS) se considera silencio siempre.
const MIN_SPEECH_RMS: f32 = 0.0015;
/// La voz debe superar el ruido de fondo por este factor.
const NOISE_FACTOR: f32 = 2.0;
/// Memoria para estimar el ruido de fondo: 30 s.
const HISTORY_FRAMES: usize = 1000;
/// Margen que se conserva antes y después de la voz: 300 ms.
const PADDING_FRAMES: usize = 10;
/// Voz mínima para que merezca la pena transcribir: 240 ms.
const MIN_SPEECH_FRAMES: usize = 8;

/// Reglas de corte `(duración mínima, pausa mínima)` en tramos de 30 ms:
/// cuanto más larga es la intervención, más corta es la pausa que basta.
const CUT_RULES: [(usize, usize); 3] = [
    (0, 40),    // cualquier duración → pausa de 1,2 s
    (100, 20),  // desde 3 s → pausa de 0,6 s
    (200, 8),   // desde 6 s → pausa de 0,24 s
];
/// Duración máxima (15 s). Si no hay pausas se corta en el punto más silencioso…
const MAX_FRAMES: usize = 500;
/// …de los últimos 5 s.
const CUT_SEARCH_FRAMES: usize = 166;

pub fn rms(audio: &[f32]) -> f32 {
    if audio.is_empty() {
        return 0.0;
    }
    (audio.iter().map(|s| s * s).sum::<f32>() / audio.len() as f32).sqrt()
}

/// Umbral de voz a partir del RMS de los tramos: el percentil 10 es el ruido de fondo.
fn speech_threshold(levels: impl Iterator<Item = f32>) -> f32 {
    let mut sorted: Vec<f32> = levels.collect();
    if sorted.is_empty() {
        return MIN_SPEECH_RMS;
    }
    sorted.sort_unstable_by(f32::total_cmp);
    (sorted[sorted.len() / 10] * NOISE_FACTOR).max(MIN_SPEECH_RMS)
}

/// Índice del tramo más silencioso (media de tres tramos) dentro de `range`.
fn quietest(levels: &[f32], range: Range<usize>) -> usize {
    let smooth = |i: usize| {
        let w = &levels[i.saturating_sub(1)..(i + 2).min(levels.len())];
        w.iter().sum::<f32>() / w.len() as f32
    };
    range.clone()
        .min_by(|&a, &b| smooth(a).total_cmp(&smooth(b)))
        .unwrap_or(range.start)
}

// ── Audio en vivo ─────────────────────────────────────────────────────────

/// Un trozo de audio listo para transcribir.
#[derive(Clone, Debug, PartialEq)]
pub struct Utterance {
    /// Posición de la primera muestra dentro del flujo.
    pub start: u64,
    pub samples: Vec<f32>,
}

#[derive(Default)]
pub struct Segmenter {
    buf: Vec<f32>,
    /// RMS de cada tramo completo de `buf`.
    levels: Vec<f32>,
    start: u64,
    history: VecDeque<f32>,
    speech_frames: usize,
    trailing_silence: usize,
}

impl Segmenter {
    pub fn push(&mut self, samples: &[f32]) -> Vec<Utterance> {
        self.buf.extend_from_slice(samples);
        let mut out = Vec::new();
        while self.buf.len() >= (self.levels.len() + 1) * FRAME {
            let i = self.levels.len();
            let level = rms(&self.buf[i * FRAME..(i + 1) * FRAME]);
            out.extend(self.push_frame(level));
        }
        out
    }

    /// Devuelve lo que quede pendiente al detener la captura.
    pub fn flush(&mut self) -> Option<Utterance> {
        let len = self.buf.len();
        self.take(len)
    }

    fn push_frame(&mut self, level: f32) -> Option<Utterance> {
        self.levels.push(level);
        self.history.push_back(level);
        if self.history.len() > HISTORY_FRAMES {
            self.history.pop_front();
        }

        if level > speech_threshold(self.history.iter().copied()) {
            self.speech_frames += 1;
            self.trailing_silence = 0;
        } else {
            self.trailing_silence += 1;
        }

        let n = self.levels.len();
        if self.speech_frames == 0 {
            // Todavía nadie habla: conservar solo el margen previo.
            if n > PADDING_FRAMES {
                self.discard((n - PADDING_FRAMES) * FRAME);
            }
            return None;
        }

        if CUT_RULES.iter().any(|&(len, pause)| n >= len && self.trailing_silence >= pause) {
            let keep = PADDING_FRAMES.min(self.trailing_silence / 2);
            return self.take((n - keep) * FRAME);
        }
        if n >= MAX_FRAMES {
            let cut = quietest(&self.levels, n - CUT_SEARCH_FRAMES..n);
            return self.take(cut * FRAME);
        }
        None
    }

    fn discard(&mut self, samples: usize) {
        self.buf.drain(..samples);
        self.levels.drain(..(samples / FRAME).min(self.levels.len()));
        self.start += samples as u64;
    }

    /// Extrae las primeras `samples` muestras; el resto queda para la siguiente.
    fn take(&mut self, samples: usize) -> Option<Utterance> {
        let enough_speech = self.speech_frames >= MIN_SPEECH_FRAMES;
        let utterance = Utterance { start: self.start, samples: self.buf[..samples].to_vec() };
        self.discard(samples);

        let threshold = speech_threshold(self.history.iter().copied());
        self.speech_frames = self.levels.iter().filter(|&&l| l > threshold).count();
        self.trailing_silence = self.levels.iter().rev().take_while(|&&l| l <= threshold).count();

        enough_speech.then_some(utterance)
    }
}

// ── Audio completo (archivos) ─────────────────────────────────────────────

fn frame_levels(audio: &[f32]) -> Vec<f32> {
    audio.chunks(FRAME).map(rms).collect()
}

/// Divide el audio en trozos contiguos de `max_secs` como máximo, cortando en
/// el punto más silencioso del último tercio para no partir palabras.
pub fn split_at_pauses(audio: &[f32], max_secs: usize) -> Vec<Range<usize>> {
    let levels = frame_levels(audio);
    let max = max_secs * WHISPER_SAMPLE_RATE as usize / FRAME;
    let mut out = Vec::new();
    let mut start = 0;
    while levels.len() - start > max {
        let cut = quietest(&levels, start + max * 2 / 3..start + max);
        out.push(start * FRAME..cut * FRAME);
        start = cut;
    }
    if start < levels.len() {
        out.push(start * FRAME..audio.len());
    }
    out
}

/// Regiones con voz (en muestras). Se unen las separadas por menos de 300 ms.
pub fn speech_regions(audio: &[f32]) -> Vec<Range<usize>> {
    let levels = frame_levels(audio);
    let threshold = speech_threshold(levels.iter().copied());
    let mut out: Vec<Range<usize>> = Vec::new();
    for (i, _) in levels.iter().enumerate().filter(|&(_, &l)| l > threshold) {
        let (from, to) = (i * FRAME, ((i + 1) * FRAME).min(audio.len()));
        match out.last_mut() {
            Some(last) if from - last.end < PADDING_FRAMES * FRAME => last.end = to,
            _ => out.push(from..to),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = WHISPER_SAMPLE_RATE as usize;

    /// «Voz» sintética: tono con sílabas (4 Hz), como la dinámica del habla.
    fn voice(secs: f64) -> Vec<f32> {
        (0..(secs * SR as f64) as usize)
            .map(|i| {
                let t = i as f32 / SR as f32;
                (t * 1200.0).sin() * 0.3 * (t * 4.0 * std::f32::consts::PI).sin().abs().max(0.02)
            })
            .collect()
    }

    fn silence(secs: f64) -> Vec<f32> {
        vec![0.0002; (secs * SR as f64) as usize]
    }

    fn run(audio: &[f32], block: usize) -> Vec<Utterance> {
        let mut s = Segmenter::default();
        let mut out: Vec<_> = audio.chunks(block).flat_map(|c| s.push(c)).collect();
        out.extend(s.flush());
        out
    }

    fn assert_disjoint(utts: &[Utterance], audio: &[f32]) {
        for u in utts {
            let from = u.start as usize;
            assert_eq!(u.samples, audio[from..from + u.samples.len()], "muestras alteradas");
        }
        for w in utts.windows(2) {
            assert!(w[0].start + w[0].samples.len() as u64 <= w[1].start, "hay solapamiento");
        }
    }

    #[test]
    fn rms_of_empty_is_zero() {
        assert_eq!(rms(&[]), 0.0);
        assert!((rms(&[0.5, -0.5]) - 0.5).abs() < 1e-6);
        assert_eq!(speech_threshold(std::iter::empty()), MIN_SPEECH_RMS);
        assert_eq!(quietest(&[], 3..3), 3);
    }

    #[test]
    fn silence_and_clicks_produce_nothing() {
        assert!(run(&silence(20.0), 1000).is_empty());
        let mut click = silence(3.0);
        click[SR..SR + 800].fill(0.5);
        assert!(run(&click, 777).is_empty());
    }

    #[test]
    fn cuts_at_pauses_without_overlap() {
        let mut audio = silence(1.0);
        for _ in 0..4 {
            audio.extend(voice(4.0));
            audio.extend(silence(0.9));
        }
        let utts = run(&audio, 1234);
        assert_eq!(utts.len(), 4);
        assert_disjoint(&utts, &audio);
    }

    #[test]
    fn long_monologue_is_cut_contiguously() {
        // Sin pausas: los cortes deben ser contiguos (ni pérdida ni repetición).
        let audio = voice(60.0);
        let utts = run(&audio, 4096);
        assert!(utts.len() >= 4);
        assert_disjoint(&utts, &audio);
        for w in utts.windows(2) {
            assert_eq!(w[0].start + w[0].samples.len() as u64, w[1].start);
        }
        assert!(utts.iter().all(|u| u.samples.len() <= MAX_FRAMES * FRAME));
        let total: usize = utts.iter().map(|u| u.samples.len()).sum();
        assert!(total + SR >= audio.len(), "se ha perdido audio: {total} de {}", audio.len());
    }

    #[test]
    fn noise_floor_adapts_and_history_is_bounded() {
        let mut s = Segmenter::default();
        s.push(&vec![0.01; 40 * SR]);
        assert_eq!(s.history.len(), HISTORY_FRAMES);
        assert_eq!(s.speech_frames, 0);
    }

    #[test]
    fn flush_returns_last_words_once() {
        let mut s = Segmenter::default();
        let audio = voice(2.0);
        assert!(s.push(&audio).is_empty());
        assert!(s.flush().is_some());
        assert!(s.flush().is_none());
    }

    #[test]
    fn split_covers_everything() {
        let mut audio = voice(25.0);
        audio.extend(silence(1.0));
        audio.extend(voice(25.0));
        let parts = split_at_pauses(&audio, 30);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].start, 0);
        assert_eq!(parts[0].end, parts[1].start);
        assert_eq!(parts[1].end, audio.len());
        assert!((25 * SR..26 * SR).contains(&parts[0].end), "debe cortar en el silencio");
        assert!(split_at_pauses(&[], 30).is_empty());
    }

    #[test]
    fn regions_follow_speech() {
        let mut audio = silence(1.0);
        audio.extend(voice(2.0));
        audio.extend(silence(1.0));
        audio.extend(voice(1.0));
        let r = speech_regions(&audio);
        assert_eq!(r.len(), 2, "{r:?}");
        assert!(r[0].start.abs_diff(SR) < 2000 && r[0].end.abs_diff(3 * SR) < 2000);
        assert!(speech_regions(&silence(2.0)).is_empty());
    }
}
