//! Detección de voces superpuestas (dos personas hablando a la vez).
//!
//! El modelo de pyannote mira 10 s de audio y dice, cada 17 ms, cuáles de hasta tres
//! voces locales suenan. Quién es cada voz local se deduce de los momentos en que
//! habla sola, comparándolos con los turnos ya identificados.

use anyhow::{Result, anyhow, ensure};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashMap;
use std::path::Path;

use crate::data::WHISPER_SAMPLE_RATE;
use crate::diarize::{Turn, speaker_at};

const SR: usize = WHISPER_SAMPLE_RATE as usize;
const WINDOW: usize = 10 * SR;
const HOP: usize = 5 * SR;
/// Los tramos de la red avanzan 270 muestras y ven 991.
const FRAME_STEP: f64 = 270.0 / SR as f64;
const FRAME_CENTER: f64 = 991.0 / 2.0 / SR as f64;
/// Clases de salida: silencio, 3 voces sueltas y sus 3 parejas.
const CLASSES: usize = 7;
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// Un solape más corto es un «sí» o un cambio de turno rápido.
const MIN_OVERLAP: f64 = 0.4;
/// Parte de la frase que debe solaparse (o segundos) para mencionar a la segunda persona.
const MIN_SHARE: f64 = 0.35;
const LONG_OVERLAP: f64 = 1.0;

/// Momento en que hablan dos personas a la vez.
#[derive(Clone, Debug, PartialEq)]
pub struct Overlap {
    pub start: f64,
    pub end: f64,
    /// Instantes en los que cada una habla sola: sirven para saber quién es.
    alone: [Vec<f64>; 2],
}

impl Overlap {
    /// Las dos personas, si se sabe quiénes son y son distintas.
    fn speakers(&self, turns: &[Turn]) -> Option<(usize, usize)> {
        let who = |times: &[f64]| {
            let mut votes: HashMap<usize, usize> = HashMap::new();
            for speaker in times.iter().filter_map(|&t| speaker_at(turns, t)) {
                *votes.entry(speaker).or_default() += 1;
            }
            votes.into_iter().max_by_key(|&(speaker, n)| (n, std::cmp::Reverse(speaker))).map(|(s, _)| s)
        };
        let (a, b) = (who(&self.alone[0])?, who(&self.alone[1])?);
        (a != b).then_some((a, b))
    }
}

pub struct OverlapDetector {
    session: Session,
}

impl OverlapDetector {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self { session: crate::diarize::load_onnx(path)? })
    }

    /// `cancelled` se consulta en cada ventana; al cancelar se devuelve lo encontrado.
    pub fn detect(&mut self, audio: &[f32], cancelled: &dyn Fn() -> bool) -> Result<Vec<Overlap>> {
        let mut out: Vec<Overlap> = Vec::new();
        let mut start = 0;
        loop {
            let mut window = audio[start..audio.len().min(start + WINDOW)].to_vec();
            let last = start + WINDOW >= audio.len();
            window.resize(WINDOW, 0.0);
            let classes = self.classify(window)?;
            // Las ventanas se solapan: cada una aporta solo su parte central.
            let from = if start == 0 { 0.0 } else { (start + HOP / 2) as f64 / SR as f64 };
            let to = if last { f64::MAX } else { (start + WINDOW - HOP / 2) as f64 / SR as f64 };
            for mut o in overlaps_in(&classes, start as f64 / SR as f64) {
                o.start = o.start.max(from);
                o.end = o.end.min(to);
                if o.end - o.start >= MIN_OVERLAP {
                    out.push(o);
                }
            }
            if last || cancelled() {
                return Ok(out);
            }
            start += HOP;
        }
    }

    /// Clase más probable en cada tramo.
    fn classify(&mut self, window: Vec<f32>) -> Result<Vec<usize>> {
        let tensor = Tensor::from_array(([1, 1, WINDOW], window))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (_, scores) = outputs[0].try_extract_tensor::<f32>()?;
        ensure!(scores.len() % CLASSES == 0, "el modelo de voces superpuestas no es el esperado");
        scores.chunks_exact(CLASSES)
            .map(|c| (0..CLASSES).max_by(|&a, &b| c[a].total_cmp(&c[b])).ok_or_else(|| anyhow!("sin clases")))
            .collect()
    }
}

fn overlaps_in(classes: &[usize], offset: f64) -> Vec<Overlap> {
    let time = |i: usize| offset + i as f64 * FRAME_STEP + FRAME_CENTER;
    let alone = |voice: usize| -> Vec<f64> {
        // Uno de cada seis tramos (≈0,1 s) es suficiente para votar.
        classes.iter().enumerate().filter(|&(_, &c)| c == voice + 1).map(|(i, _)| time(i)).step_by(6).collect()
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < classes.len() {
        let run = classes[i..].iter().take_while(|&&c| c == classes[i]).count();
        if classes[i] > PAIRS.len() {
            let (a, b) = PAIRS[classes[i] - PAIRS.len() - 1];
            out.push(Overlap { start: time(i), end: time(i + run), alone: [alone(a), alone(b)] });
        }
        i += run;
    }
    out
}

/// Segunda persona que habla durante la frase `start..end` de `speaker`, si la hay.
pub fn second_speaker(overlaps: &[Overlap], turns: &[Turn], start: f64, end: f64, speaker: usize) -> Option<usize> {
    let mut time: HashMap<usize, f64> = HashMap::new();
    for o in overlaps {
        let shared = o.end.min(end) - o.start.max(start);
        if shared <= 0.0 {
            continue;
        }
        let Some((a, b)) = o.speakers(turns) else { continue };
        for other in [a, b].into_iter().filter(|&s| s != speaker) {
            // Si la frase no es de ninguna de las dos, no se sabe a cuál añadir.
            if a == speaker || b == speaker {
                *time.entry(other).or_default() += shared;
            }
        }
    }
    time.into_iter()
        .filter(|&(_, t)| t >= LONG_OVERLAP || t >= MIN_SHARE * (end - start))
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
        .map(|(s, _)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turn(start: f64, end: f64, speaker: usize) -> Turn {
        Turn { start, end, speaker }
    }

    fn frames(plan: &[(usize, f64)]) -> Vec<usize> {
        plan.iter().flat_map(|&(class, secs)| vec![class; (secs / FRAME_STEP) as usize]).collect()
    }

    #[test]
    fn both_people_are_named_when_they_overlap() {
        // Voz 0 sola 3 s, 0+2 a la vez 2 s, voz 2 sola 3 s.
        let overlaps = overlaps_in(&frames(&[(1, 3.0), (5, 2.0), (3, 3.0)]), 10.0);
        assert_eq!(overlaps.len(), 1);
        assert!((overlaps[0].start - 13.0).abs() < 0.1 && (overlaps[0].end - 15.0).abs() < 0.1);

        let turns = [turn(10.0, 14.0, 4), turn(14.0, 18.0, 7)];
        assert_eq!(second_speaker(&overlaps, &turns, 11.0, 15.0, 4), Some(7));
        assert_eq!(second_speaker(&overlaps, &turns, 14.0, 18.0, 7), Some(4));
        assert_eq!(second_speaker(&overlaps, &turns, 10.0, 13.1, 4), None); // apenas se tocan
        assert_eq!(second_speaker(&overlaps, &turns, 16.0, 18.0, 7), None);
        assert_eq!(second_speaker(&overlaps, &turns, 13.0, 15.0, 9), None); // no es de ninguna
        // La misma persona en los dos papeles, o nadie identificado.
        assert_eq!(second_speaker(&overlaps, &[turn(10.0, 18.0, 4)], 11.0, 15.0, 4), None);
        assert_eq!(second_speaker(&overlaps, &[], 11.0, 15.0, 4), None);
    }

    #[test]
    fn someone_who_never_speaks_alone_is_not_guessed() {
        let overlaps = overlaps_in(&frames(&[(1, 3.0), (4, 2.0), (0, 1.0)]), 0.0);
        assert_eq!(overlaps[0].speakers(&[turn(0.0, 6.0, 0)]), None);
    }

    #[test]
    fn detects_in_long_audio_with_the_real_engine() {
        // El modelo de prueba distingue por volumen: flojo = voz 0, medio = ambas, fuerte = voz 1.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/overlap.onnx");
        let mut detector = OverlapDetector::load(&path).unwrap();
        let audio: Vec<f32> = [(0.1, 9), (0.3, 2), (0.5, 12)].iter()
            .flat_map(|&(volume, secs)| vec![volume; secs * SR]).collect();
        let found = detector.detect(&audio, &|| false).unwrap();
        // Está en dos ventanas (0-10 y 5-15), pero no se cuenta dos veces.
        assert_eq!(found.iter().map(|o| (o.end - o.start).round()).sum::<f64>(), 2.0, "{found:?}");
        let turns = [turn(0.0, 10.0, 3), turn(10.0, 23.0, 1)];
        assert_eq!(second_speaker(&found, &turns, 8.0, 11.0, 3), Some(1));
        // Cancelado tras la primera ventana, y audio más corto que una ventana.
        assert!(detector.detect(&audio, &|| true).unwrap().len() <= 1);
        assert!(detector.detect(&vec![0.0; SR], &|| false).unwrap().is_empty());

        // Un modelo que no es el de voces superpuestas.
        let other = path.with_file_name("embed_time_first.onnx");
        assert!(OverlapDetector::load(&other).unwrap().detect(&audio, &|| false).is_err());
    }
}
