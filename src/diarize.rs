//! Identificación de hablantes.
//!
//! 1. Se localizan las zonas con voz y se recorren con ventanas cortas (1,5 s),
//!    para que cada ventana contenga normalmente a una sola persona.
//! 2. Cada ventana se convierte en un vector de voz (Wespeaker, ONNX).
//! 3. Las ventanas se agrupan por parecido (enlace medio): cada grupo es un hablante.
//! 4. Cada palabra transcrita recibe el hablante de la ventana que la cubre.

use anyhow::{Result, anyhow};
use ndarray::{Array2, Axis};
use ort::environment::Environment;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::collections::HashMap;
use std::path::Path;
use std::sync::LazyLock;
use std::sync::Arc;

use crate::asr::Word;
use crate::overlap::{Overlap, second_speaker};
use crate::data::{DiarizeConfig, DiarizeMode, WHISPER_SAMPLE_RATE};
use crate::segmenter::speech_regions;

const SR: usize = WHISPER_SAMPLE_RATE as usize;

// Características estándar de Kaldi/Wespeaker.
const N_MELS: usize = 80;
const FFT_SIZE: usize = 512;
const FRAME_LEN: usize = 400; // 25 ms
const FRAME_SHIFT: usize = 160; // 10 ms
const PRE_EMPHASIS: f32 = 0.97;
const MEL_LOW_HZ: f32 = 20.0;

/// Ventana de análisis y paso. Más larga mezclaría a varias personas.
const WINDOW: usize = SR * 3 / 2;
const HOP: usize = SR * 3 / 4;
/// Voz mínima para obtener un vector útil.
const MIN_WINDOW: usize = SR / 2;

/// Similitud media por encima de la cual dos grupos son la misma persona.
/// Con ventanas de 1,5 s este modelo da ≈0,56 para la misma voz y ≈0,08 para
/// voces distintas.
pub const DEFAULT_COSINE_THRESHOLD: f32 = 0.35;
/// Umbral más exigente cuando el usuario indica el máximo de hablantes: ese
/// máximo ya evita que aparezcan hablantes de más.
const CAPPED_THRESHOLD: f32 = 0.45;
/// Un grupo con menos ventanas se considera ruido, no un hablante.
const MIN_CLUSTER: usize = 4;
/// Ventanas que participan en la agrupación; el resto se asigna al grupo más parecido.
const MAX_CLUSTER_WINDOWS: usize = 1200;

// ── Características (log mel filterbank) ──────────────────────────────────

struct Fbank {
    window: Vec<f32>,
    filters: Vec<Vec<f32>>,
    fft: Arc<dyn Fft<f32>>,
}

impl Fbank {
    fn new() -> Self {
        let window = (0..FRAME_LEN)
            .map(|n| 0.54 - 0.46 * (2.0 * std::f32::consts::PI * n as f32 / (FRAME_LEN - 1) as f32).cos())
            .collect();
        Self { window, filters: mel_filters(), fft: FftPlanner::new().plan_fft_forward(FFT_SIZE) }
    }

    /// Matriz [tramos × 80] equivalente a `kaldi.fbank` con sustracción de la media.
    fn compute(&self, audio: &[f32]) -> Array2<f32> {
        let frames = audio.len().saturating_sub(FRAME_LEN) / FRAME_SHIFT + 1;
        let mut out = Array2::zeros((frames, N_MELS));
        for (i, mut row) in out.rows_mut().into_iter().enumerate() {
            let src = &audio[(i * FRAME_SHIFT).min(audio.len())..];
            // El modelo se entrenó con muestras en escala de 16 bits.
            let mut frame: Vec<f32> = src.iter().take(FRAME_LEN).map(|s| s * 32768.0).collect();
            frame.resize(FRAME_LEN, 0.0);
            let mean = frame.iter().sum::<f32>() / FRAME_LEN as f32;
            frame.iter_mut().for_each(|s| *s -= mean);
            for j in (1..FRAME_LEN).rev() {
                frame[j] -= PRE_EMPHASIS * frame[j - 1];
            }
            frame[0] -= PRE_EMPHASIS * frame[0];

            let mut spectrum: Vec<Complex<f32>> =
                frame.iter().zip(&self.window).map(|(s, w)| Complex::new(s * w, 0.0)).collect();
            spectrum.resize(FFT_SIZE, Complex::default());
            self.fft.process(&mut spectrum);

            for (cell, filter) in row.iter_mut().zip(&self.filters) {
                let energy: f32 = filter.iter().zip(&spectrum).map(|(f, c)| f * c.norm_sqr()).sum();
                *cell = energy.max(f32::EPSILON).ln();
            }
        }
        let mean = out.mean_axis(Axis(0)).expect("siempre hay al menos un tramo");
        out -= &mean;
        out
    }
}

/// Filtros triangulares definidos en escala mel. (Calcularlos redondeando a
/// bins de la FFT dejaba filtros graves vacíos, justo donde está el tono de voz.)
fn mel_filters() -> Vec<Vec<f32>> {
    let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
    let (low, high) = (mel(MEL_LOW_HZ), mel(SR as f32 / 2.0));
    let step = (high - low) / (N_MELS + 1) as f32;
    (0..N_MELS)
        .map(|m| {
            let center = low + (m + 1) as f32 * step;
            (0..FFT_SIZE / 2)
                .map(|bin| {
                    let x = mel(bin as f32 * SR as f32 / FFT_SIZE as f32);
                    (1.0 - (x - center).abs() / step).max(0.0)
                })
                .collect()
        })
        .collect()
}

// ── Vectores de voz ───────────────────────────────────────────────────────

/// Convierte un fragmento de voz en un vector unitario que identifica al hablante.
pub trait Embedder: Send {
    fn embed(&mut self, audio: &[f32]) -> Result<Vec<f32>>;
}

/// ONNX Runtime solo admite un entorno por proceso, así que se comparte y no se cierra nunca.
static ONNX: LazyLock<Result<Environment, String>> =
    LazyLock::new(|| ort::init().build().map_err(|e| e.to_string()));

/// Carga un modelo ONNX para la CPU.
pub fn load_onnx(path: &Path) -> Result<Session> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    crate::glibc_compat::link();
    let err = |e: &dyn std::fmt::Debug| anyhow!("Error cargando {}: {e:?}", path.display());
    Session::builder(ONNX.as_ref().map_err(|e| err(e))?)
        .map_err(|e| err(&e))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| err(&e))?
        .commit_from_file(path)
        .map_err(|e| err(&e))
}

pub struct OnnxEmbedder {
    session: Session,
    fbank: Fbank,
    /// `true` si el modelo espera [1, 80, T] en lugar de [1, T, 80].
    mels_first: bool,
}

impl OnnxEmbedder {
    pub fn load(path: &Path) -> Result<Self> {
        let session = load_onnx(path)?;
        let mels_first = session.inputs().first()
            .and_then(|i| i.dtype().tensor_shape())
            .is_some_and(|s| s.get(1) == Some(&(N_MELS as i64)));
        Ok(Self { session, fbank: Fbank::new(), mels_first })
    }
}

impl Embedder for OnnxEmbedder {
    fn embed(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        let feats = self.fbank.compute(audio);
        let frames = feats.nrows();
        let (shape, data) = if self.mels_first {
            ([1, N_MELS, frames], feats.t().iter().copied().collect::<Vec<f32>>())
        } else {
            ([1, frames, N_MELS], feats.iter().copied().collect())
        };
        let tensor = Tensor::from_array((shape, data))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (_, values) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(unit(values.to_vec()))
    }
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Vector de voz de un intervalo (en segundos).
#[derive(Clone, Debug)]
pub struct VoiceWindow {
    pub start: f64,
    pub end: f64,
    pub embedding: Vec<f32>,
}

/// Ventanas de análisis sobre las zonas con voz.
fn plan_windows(audio: &[f32]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for region in speech_regions(audio) {
        if region.len() < MIN_WINDOW {
            continue;
        }
        let mut start = region.start;
        while start + WINDOW < region.end {
            out.push((start, start + WINDOW));
            start += HOP;
        }
        // La última se alinea con el final de la zona.
        out.push((region.end.saturating_sub(WINDOW).max(region.start), region.end));
    }
    out
}

/// Calcula los vectores de voz de todo el audio. `progress` recibe la fracción
/// completada y devuelve `false` para cancelar.
pub fn voice_windows(
    embedder: &mut dyn Embedder,
    audio: &[f32],
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<Vec<VoiceWindow>> {
    let plan = plan_windows(audio);
    let mut out = Vec::with_capacity(plan.len());
    for (i, &(from, to)) in plan.iter().enumerate() {
        if !progress(i as f32 / plan.len() as f32) {
            break;
        }
        out.push(VoiceWindow {
            start: from as f64 / SR as f64,
            end: to as f64 / SR as f64,
            embedding: embedder.embed(&audio[from..to])?,
        });
    }
    Ok(out)
}

// ── Agrupación ────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Speakers {
    /// Se deduce del parecido entre voces.
    Auto { threshold: f32 },
    /// Número conocido (archivo completo).
    Exactly(usize),
    /// Máximo conocido (en vivo: puede que aún no hayan hablado todos).
    AtMost(usize),
}

impl Speakers {
    pub fn for_file(config: &DiarizeConfig) -> Self {
        match config.mode {
            DiarizeMode::Auto => Self::Auto { threshold: config.threshold },
            DiarizeMode::Manual => Self::Exactly(config.num_speakers.max(1)),
        }
    }

    pub fn for_live(config: &DiarizeConfig) -> Self {
        match config.mode {
            DiarizeMode::Auto => Self::Auto { threshold: config.threshold },
            DiarizeMode::Manual => Self::AtMost(config.num_speakers.max(1)),
        }
    }
}

/// Asigna un hablante (0, 1, 2… por orden de aparición) a cada vector.
pub fn cluster(embeddings: &[&[f32]], speakers: Speakers) -> Vec<usize> {
    let n = embeddings.len();
    if n == 0 {
        return vec![];
    }
    let m = n.min(MAX_CLUSTER_WINDOWS);
    let sample: Vec<&[f32]> = (0..m).map(|i| embeddings[i * n / m]).collect();
    let merges = dendrogram(&sample);

    let mut groups = match speakers {
        Speakers::Auto { threshold } => cut_by_similarity(m, &merges, threshold),
        Speakers::Exactly(k) => cut_by_count(m, &merges, k),
        Speakers::AtMost(_) => cut_by_similarity(m, &merges, CAPPED_THRESHOLD),
    };
    if let Speakers::AtMost(k) = speakers
        && groups.len() > k
    {
        groups = cut_by_count(m, &merges, k);
    }

    // Reasignar cada ventana al centro más parecido: absorbe grupos espurios.
    let centers: Vec<Vec<f32>> = groups.iter()
        .map(|members| {
            let mut c = vec![0.0; sample[0].len()];
            for &i in members {
                c.iter_mut().zip(sample[i]).for_each(|(c, v)| *c += v);
            }
            unit(c)
        })
        .collect();
    let labels = embeddings.iter().map(|e| {
        (0..centers.len()).max_by(|&a, &b| dot(e, &centers[a]).total_cmp(&dot(e, &centers[b]))).unwrap_or(0)
    });
    let mut order: Vec<usize> = Vec::new();
    labels.map(|l| order.iter().position(|&o| o == l).unwrap_or_else(|| {
        order.push(l);
        order.len() - 1
    })).collect()
}

/// Fusiones sucesivas `(a, b, similitud)` con enlace medio: `b` se une a `a`.
fn dendrogram(e: &[&[f32]]) -> Vec<(usize, usize, f32)> {
    let n = e.len();
    let mut sim: Vec<Vec<f32>> = e.iter().map(|a| e.iter().map(|b| dot(a, b)).collect()).collect();
    let mut size = vec![1.0f32; n];
    let mut active: Vec<usize> = (0..n).collect();
    let nearest = |sim: &[Vec<f32>], active: &[usize], i: usize| {
        active.iter().copied().filter(|&j| j != i)
            .max_by(|&a, &b| sim[i][a].total_cmp(&sim[i][b])).unwrap_or(i)
    };
    let mut best: Vec<usize> = (0..n).map(|i| nearest(&sim, &active, i)).collect();
    let mut merges = Vec::with_capacity(n.saturating_sub(1));

    while active.len() > 1 {
        let a = active.iter().copied()
            .max_by(|&x, &y| sim[x][best[x]].total_cmp(&sim[y][best[y]])).expect("hay grupos activos");
        let b = best[a];
        merges.push((a, b, sim[a][b]));
        active.retain(|&i| i != b);
        for &i in active.iter().filter(|&&i| i != a) {
            let s = (sim[a][i] * size[a] + sim[b][i] * size[b]) / (size[a] + size[b]);
            sim[a][i] = s;
            sim[i][a] = s;
        }
        size[a] += size[b];
        for &i in &active {
            if i == a || best[i] == a || best[i] == b {
                best[i] = nearest(&sim, &active, i);
            }
        }
    }
    merges
}

fn apply(groups: &mut [Vec<usize>], (a, b, _): (usize, usize, f32)) {
    let moved = std::mem::take(&mut groups[b]);
    groups[a].extend(moved);
}

/// Grupos con entidad suficiente para ser un hablante; si ninguno la tiene, el mayor.
fn substantial(groups: &[Vec<usize>], min: usize) -> Vec<Vec<usize>> {
    let big: Vec<_> = groups.iter().filter(|g| g.len() >= min).cloned().collect();
    if big.is_empty() {
        return groups.iter().max_by_key(|g| g.len()).cloned().into_iter().collect();
    }
    big
}

fn min_cluster(windows: usize, speakers: usize) -> usize {
    (windows / (2 * speakers)).clamp(1, MIN_CLUSTER)
}

fn cut_by_similarity(n: usize, merges: &[(usize, usize, f32)], threshold: f32) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    for &m in merges.iter().take_while(|m| m.2 >= threshold) {
        apply(&mut groups, m);
    }
    substantial(&groups, min_cluster(n, 2))
}

/// Último nivel del árbol con `k` grupos sustanciales. No basta con parar al
/// quedar `k` grupos: una tos o un ruido aislados ocuparían el sitio de un hablante.
fn cut_by_count(n: usize, merges: &[(usize, usize, f32)], k: usize) -> Vec<Vec<usize>> {
    let min = min_cluster(n, k);
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut best: Vec<Vec<usize>> = Vec::new();
    for step in 0..=merges.len() {
        let big = groups.iter().filter(|g| g.len() >= min).count();
        if big <= k && big >= best.len() {
            best = substantial(&groups, min);
        }
        if let Some(&m) = merges.get(step) {
            apply(&mut groups, m);
        }
    }
    best
}

// ── Palabras → hablantes ──────────────────────────────────────────────────

/// Intervalo atribuido a un hablante.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    pub speaker: usize,
}

/// Frase (o parte) dicha por una sola persona.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub speaker: Option<usize>,
}

/// Hablante de la ventana cuyo centro queda más cerca de `t`.
pub fn speaker_at(turns: &[Turn], t: f64) -> Option<usize> {
    let distance = |w: &Turn| ((w.start + w.end) / 2.0 - t).abs();
    turns.iter().min_by(|a, b| distance(a).total_cmp(&distance(b))).map(|w| w.speaker)
}

fn ends_sentence(w: &Word) -> bool {
    w.text.trim_end().ends_with(['.', '?', '!', '…', '。', '？', '！'])
}

/// Divide una frase de Whisper cuando cambia el hablante.
pub fn split_by_speaker(words: &[Word], turns: &[Turn]) -> Vec<Piece> {
    let mut labels: Vec<Option<usize>> =
        words.iter().map(|w| speaker_at(turns, (w.start + w.end) / 2.0)).collect();
    absorb_blips(words, &mut labels);
    snap_to_sentences(words, &mut labels);

    let mut pieces: Vec<Piece> = Vec::new();
    for (w, &speaker) in words.iter().zip(&labels) {
        match pieces.last_mut() {
            Some(p) if p.speaker == speaker => {
                p.text.push_str(&w.text);
                p.end = w.end;
            }
            _ => pieces.push(Piece { start: w.start, end: w.end, text: w.text.clone(), speaker }),
        }
    }
    pieces.iter_mut().for_each(|p| p.text = p.text.trim().to_string());
    pieces.retain(|p| !p.text.is_empty());
    pieces
}

/// Una palabra suelta en mitad de la frase de otro es un error de asignación,
/// salvo que sea una frase completa («Sí.»).
fn absorb_blips(words: &[Word], labels: &mut [Option<usize>]) {
    // La primera palabra, al final: solo entonces se sabe si la siguiente era fiable.
    for i in (1..words.len()).chain(0..words.len().min(1)) {
        let prev = i.checked_sub(1).map(|p| labels[p]);
        let next = labels.get(i + 1).copied();
        let alone = prev != Some(labels[i]) && next != Some(labels[i]);
        let sentence = (i + 1 == words.len() || ends_sentence(&words[i])) && i > 0 && ends_sentence(&words[i - 1])
            || i == 0 && ends_sentence(&words[0]);
        if alone && !sentence {
            labels[i] = prev.or(next).unwrap_or(labels[i]);
        }
    }
}

/// Los cambios de hablante suelen coincidir con un final de frase: si hay uno a
/// dos palabras o menos, se mueve el cambio hasta allí.
fn snap_to_sentences(words: &[Word], labels: &mut [Option<usize>]) {
    let mut i = 1;
    while i < words.len() {
        if labels[i] == labels[i - 1] || ends_sentence(&words[i - 1]) {
            i += 1;
            continue;
        }
        let (before, after) = (labels[i - 1], labels[i]);
        let is_end = |j: usize| j >= 1 && j < words.len() && ends_sentence(&words[j - 1]);
        if is_end(i + 1) || is_end(i + 2) {
            let to = if is_end(i + 1) { i + 1 } else { i + 2 };
            labels[i..to].fill(before);
            i = to;
        } else if let Some(from) = (1..=2).filter_map(|d| i.checked_sub(d)).find(|&j| is_end(j)) {
            labels[from..i].fill(after);
        }
        i += 1;
    }
}

// ── Seguimiento en vivo ───────────────────────────────────────────────────

struct TrackedLine {
    id: u64,
    utterance: u64,
    start: f64,
    end: f64,
    speaker: usize,
    also: Option<usize>,
}

/// Nuevo hablante de una línea ya escrita.
#[derive(Clone, Debug, PartialEq)]
pub struct Correction {
    pub line: u64,
    pub speaker: usize,
    /// Segunda persona que habla a la vez.
    pub also: Option<usize>,
}

/// Voz media de un hablante de la sesión.
#[derive(Clone, Debug)]
pub struct SpeakerVoice {
    pub speaker: usize,
    pub embedding: Vec<f32>,
    /// Ventanas de voz en las que se basa (una cada 0,75 s).
    pub windows: usize,
}

/// Voz media de cada hablante.
pub fn speaker_voices<'a>(windows: impl Iterator<Item = (&'a VoiceWindow, usize)>) -> Vec<SpeakerVoice> {
    let mut out: Vec<SpeakerVoice> = Vec::new();
    for (w, speaker) in windows {
        match out.iter_mut().find(|v| v.speaker == speaker) {
            Some(v) => {
                v.embedding.iter_mut().zip(&w.embedding).for_each(|(a, b)| *a += b);
                v.windows += 1;
            }
            None => out.push(SpeakerVoice { speaker, embedding: w.embedding.clone(), windows: 1 }),
        }
    }
    out.iter_mut().for_each(|v| v.embedding = unit(std::mem::take(&mut v.embedding)));
    out
}

/// Mantiene los hablantes de una sesión en vivo. Cada vez que llega audio se
/// reagrupan todas las voces oídas, así que los errores iniciales (cuando aún
/// hay poca muestra) se corrigen solos en las líneas ya escritas.
pub struct SpeakerTracker {
    speakers: Speakers,
    windows: Vec<(u64, VoiceWindow)>,
    labels: Vec<usize>,
    lines: Vec<TrackedLine>,
    overlaps: HashMap<u64, Vec<Overlap>>,
}

impl SpeakerTracker {
    pub fn new(speakers: Speakers) -> Self {
        Self { speakers, windows: Vec::new(), labels: Vec::new(), lines: Vec::new(), overlaps: HashMap::new() }
    }

    /// Incorpora las voces de una intervención y devuelve sus turnos.
    pub fn add(&mut self, utterance: u64, windows: Vec<VoiceWindow>) -> Vec<Turn> {
        if !windows.is_empty() {
            self.windows.extend(windows.into_iter().map(|w| (utterance, w)));
            let embeddings: Vec<&[f32]> = self.windows.iter().map(|(_, w)| w.embedding.as_slice()).collect();
            let fresh = cluster(&embeddings, self.speakers);
            self.labels = keep_identities(&self.labels, fresh);
        }
        self.turns(utterance)
    }

    fn turns(&self, utterance: u64) -> Vec<Turn> {
        self.windows.iter().zip(&self.labels)
            .filter(|((u, _), _)| *u == utterance)
            .map(|((_, w), &speaker)| Turn { start: w.start, end: w.end, speaker })
            .collect()
    }

    /// Registra los momentos de una intervención en que hablan dos personas a la vez.
    pub fn add_overlaps(&mut self, utterance: u64, overlaps: Vec<Overlap>) {
        self.overlaps.insert(utterance, overlaps);
    }

    /// Registra una línea ya mostrada para poder corregirla después. Devuelve la
    /// segunda persona que habla en ella, si la hay.
    pub fn track_line(&mut self, id: u64, utterance: u64, piece: &Piece) -> Option<usize> {
        let speaker = piece.speaker?;
        let also = self.also(utterance, &self.turns(utterance), piece.start, piece.end, speaker);
        self.lines.push(TrackedLine { id, utterance, start: piece.start, end: piece.end, speaker, also });
        also
    }

    fn also(&self, utterance: u64, turns: &[Turn], start: f64, end: f64, speaker: usize) -> Option<usize> {
        second_speaker(self.overlaps.get(&utterance)?, turns, start, end, speaker)
    }

    /// Voz media de cada hablante hasta ahora.
    pub fn voices(&self) -> Vec<SpeakerVoice> {
        speaker_voices(self.windows.iter().map(|(_, w)| w).zip(self.labels.iter().copied()))
    }

    /// Líneas cuyo hablante ha cambiado desde la última consulta.
    pub fn corrections(&mut self) -> Vec<Correction> {
        let mut by_utterance: HashMap<u64, Vec<Turn>> = HashMap::new();
        for ((u, w), &speaker) in self.windows.iter().zip(&self.labels) {
            by_utterance.entry(*u).or_default().push(Turn { start: w.start, end: w.end, speaker });
        }
        let mut out = Vec::new();
        let mut lines = std::mem::take(&mut self.lines);
        for line in &mut lines {
            let turns = &by_utterance[&line.utterance];
            let speaker = dominant(turns, line.start, line.end).unwrap_or(line.speaker);
            let also = self.also(line.utterance, turns, line.start, line.end, speaker);
            if (speaker, also) != (line.speaker, line.also) {
                (line.speaker, line.also) = (speaker, also);
                out.push(Correction { line: line.id, speaker, also });
            }
        }
        self.lines = lines;
        out
    }
}

/// Hablante que más tiempo ocupa entre `start` y `end`.
fn dominant(turns: &[Turn], start: f64, end: f64) -> Option<usize> {
    let mut time: HashMap<usize, f64> = HashMap::new();
    let samples = ((end - start) / 0.25).ceil().max(1.0) as usize;
    for i in 0..samples {
        let t = start + (end - start) * (i as f64 + 0.5) / samples as f64;
        *time.entry(speaker_at(turns, t)?).or_default() += 1.0;
    }
    time.into_iter().max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0))).map(|(s, _)| s)
}

/// Renumera los grupos nuevos para que cada persona conserve su número.
fn keep_identities(old: &[usize], fresh: Vec<usize>) -> Vec<usize> {
    let mut overlap: HashMap<(usize, usize), usize> = HashMap::new();
    for (&o, &f) in old.iter().zip(&fresh) {
        *overlap.entry((f, o)).or_default() += 1;
    }
    let mut pairs: Vec<_> = overlap.into_iter().collect();
    pairs.sort_by_key(|&((f, o), count)| (std::cmp::Reverse(count), f, o));

    let mut map: HashMap<usize, usize> = HashMap::new();
    for ((f, o), _) in pairs {
        if !map.contains_key(&f) && !map.values().any(|&v| v == o) {
            map.insert(f, o);
        }
    }
    for &f in &fresh {
        if !map.contains_key(&f) {
            let free = (0..).find(|id| !map.values().any(|v| v == id)).expect("siempre hay un número libre");
            map.insert(f, free);
        }
    }
    fresh.iter().map(|f| map[f]).collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Vector de prueba: persona `who` con algo de variación `jitter`.
    pub fn voice(who: usize, jitter: usize) -> Vec<f32> {
        let mut v = vec![0.0; 16];
        v[who] = 1.0;
        v[8 + jitter % 8] = 0.4;
        unit(v)
    }

    fn labels(who: &[usize], s: Speakers) -> Vec<usize> {
        let e: Vec<Vec<f32>> = who.iter().enumerate().map(|(i, &w)| voice(w, i)).collect();
        cluster(&e.iter().map(Vec::as_slice).collect::<Vec<_>>(), s)
    }

    const AUTO: Speakers = Speakers::Auto { threshold: DEFAULT_COSINE_THRESHOLD };

    fn word(start: f64, text: &str) -> Word {
        Word { start, end: start + 0.4, text: text.into() }
    }

    fn turn(start: f64, end: f64, speaker: usize) -> Turn {
        Turn { start, end, speaker }
    }

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
    }

    #[test]
    fn every_mel_filter_sees_energy() {
        let f = mel_filters();
        assert_eq!(f.len(), N_MELS);
        assert!(f.iter().all(|f| f.iter().sum::<f32>() > 0.0));
    }

    #[test]
    fn fbank_is_mean_normalised() {
        let audio: Vec<f32> = (0..SR).map(|i| (i as f32 * i as f32 * 1e-5).sin() * 0.3).collect();
        let f = Fbank::new().compute(&audio);
        assert_eq!(f.dim(), (98, 80));
        assert!(f.mean_axis(Axis(0)).unwrap().iter().all(|m| m.abs() < 1e-3));
        assert_eq!(Fbank::new().compute(&[]).dim(), (1, 80));
    }

    #[test]
    fn onnx_models_of_both_layouts() {
        let audio: Vec<f32> = (0..SR).map(|i| (i as f32 * 0.1).sin() * (i as f32 / SR as f32)).collect();
        let run = |n: &str| OnnxEmbedder::load(&fixture(n)).unwrap().embed(&audio).unwrap();
        let (a, b) = (run("embed_time_first.onnx"), run("embed_mels_first.onnx"));
        assert_eq!(a.len(), 80);
        assert!((dot(&a, &a) - 1.0).abs() < 1e-4);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-4));

        assert!(OnnxEmbedder::load(Path::new("/no/existe.onnx")).is_err());
    }

    #[test]
    fn detects_speakers_automatically() {
        assert_eq!(labels(&[0, 0, 0, 0, 1, 1, 1, 1, 0], AUTO), [0, 0, 0, 0, 1, 1, 1, 1, 0]);
        assert_eq!(labels(&[3; 10], AUTO), [0; 10]);
        assert_eq!(labels(&[5], AUTO), [0]);
        assert!(cluster(&[], AUTO).is_empty());
    }

    #[test]
    fn a_cough_does_not_take_a_speaker_slot() {
        // El 7 es un ruido aislado: con 2 hablantes debe seguir separando 0 y 1.
        let who = [0, 0, 0, 0, 7, 1, 1, 1, 1, 0, 0, 1];
        let l = labels(&who, Speakers::Exactly(2));
        assert_eq!(l.iter().max(), Some(&1));
        for (i, &w) in who.iter().enumerate().filter(|(_, w)| **w != 7) {
            assert_eq!(l[i], w);
        }
    }

    #[test]
    fn manual_count_is_a_cap_when_live() {
        assert_eq!(labels(&[0; 8], Speakers::AtMost(2)), [0; 8]);
        let l = labels(&[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], Speakers::AtMost(2));
        assert_eq!(l.iter().max(), Some(&1));
        assert_eq!(labels(&[0, 1], Speakers::Exactly(5)), [0, 1]);
    }

    #[test]
    fn long_recordings_are_subsampled() {
        let who: Vec<usize> = (0..MAX_CLUSTER_WINDOWS + 500).map(|i| i / 100 % 3).collect();
        assert_eq!(labels(&who, AUTO), who);
    }

    #[test]
    fn config_maps_to_strategy() {
        let mut c = DiarizeConfig::default();
        assert_eq!(Speakers::for_file(&c), AUTO);
        assert_eq!(Speakers::for_live(&c), AUTO);
        c.mode = DiarizeMode::Manual;
        assert_eq!(Speakers::for_file(&c), Speakers::Exactly(2));
        assert_eq!(Speakers::for_live(&c), Speakers::AtMost(2));
    }

    struct Fake;
    impl Embedder for Fake {
        fn embed(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
            Ok(vec![audio.len() as f32])
        }
    }

    #[test]
    fn windows_cover_speech_only() {
        let tone = |secs: f32| (0..(secs * SR as f32) as usize).map(|i| (i as f32 * 0.1).sin() * 0.3);
        let mut audio = vec![0.0; SR];
        audio.extend(tone(4.0));
        audio.extend(vec![0.0; SR]);
        audio.extend(tone(0.2)); // demasiado corto
        audio.extend(vec![0.0; SR]);
        audio.extend(tone(0.8));
        audio.extend(vec![0.0; SR]);
        let w = voice_windows(&mut Fake, &audio, &mut |_| true).unwrap();
        assert!(w.iter().all(|w| w.start > 0.9 && w.end - w.start <= 1.51));
        assert!(w.iter().any(|w| (w.end - 5.0).abs() < 0.1));
        assert!(w.last().unwrap().embedding[0] < WINDOW as f32);
        assert!(voice_windows(&mut Fake, &audio, &mut |p| p < 0.3).unwrap().len() < w.len());
    }

    #[test]
    fn splits_text_where_the_speaker_changes() {
        let words = [word(0.0, " Hola,"), word(0.5, " ¿qué"), word(1.0, " tal?"), word(1.5, " Muy"), word(2.0, " bien."), word(2.5, " ")];
        // El cambio detectado cae una palabra tarde: debe ajustarse al signo «?».
        let p = split_by_speaker(&words, &[turn(0.0, 1.9, 0), turn(1.4, 2.9, 1), turn(1.5, 3.0, 1)]);
        assert_eq!(p.len(), 2, "{p:?}");
        assert_eq!((p[0].text.as_str(), p[0].speaker), ("Hola, ¿qué tal?", Some(0)));
        assert_eq!((p[1].text.as_str(), p[1].speaker), ("Muy bien.", Some(1)));

        let p = split_by_speaker(&words, &[]);
        assert_eq!((p.len(), p[0].speaker), (1, None));
        assert!(split_by_speaker(&[word(0.0, " ")], &[]).is_empty());
    }

    #[test]
    fn snapping_moves_changes_in_both_directions() {
        let text = |t: &[&str], l: &[usize]| {
            let words: Vec<Word> = t.iter().enumerate().map(|(i, t)| word(i as f64, t)).collect();
            let mut labels: Vec<Option<usize>> = l.iter().map(|&x| Some(x)).collect();
            snap_to_sentences(&words, &mut labels);
            labels.into_iter().flatten().collect::<Vec<_>>()
        };
        assert_eq!(text(&["a", "b", "c.", "d", "e"], &[0, 1, 1, 1, 1]), [0, 0, 0, 1, 1]);
        assert_eq!(text(&["a", "b.", "c", "d"], &[0, 1, 1, 1]), [0, 0, 1, 1]);
        assert_eq!(text(&["a.", "b", "c", "d", "e"], &[0, 0, 0, 1, 1]), [0, 1, 1, 1, 1]);
        assert_eq!(text(&["a", "b", "c", "d", "e"], &[0, 0, 0, 1, 1]), [0, 0, 0, 1, 1]);
    }

    #[test]
    fn single_word_blips_are_absorbed_unless_a_sentence() {
        let check = |t: &[&str], l: &[usize]| {
            let words: Vec<Word> = t.iter().map(|t| word(0.0, t)).collect();
            let mut labels: Vec<Option<usize>> = l.iter().map(|&x| Some(x)).collect();
            absorb_blips(&words, &mut labels);
            labels.into_iter().flatten().collect::<Vec<_>>()
        };
        assert_eq!(check(&["a", "b", "c"], &[0, 1, 0]), [0, 0, 0]);
        assert_eq!(check(&["a", "b", "c"], &[1, 0, 0]), [0, 0, 0]);
        assert_eq!(check(&["vale.", "Sí.", "Pues"], &[0, 1, 0]), [0, 1, 0]);
        assert_eq!(check(&["a"], &[3]), [3]);
    }

    fn window(who: usize, i: usize) -> VoiceWindow {
        VoiceWindow { start: i as f64, end: i as f64 + 1.5, embedding: voice(who, i) }
    }

    #[test]
    fn tracker_corrects_earlier_lines() {
        let mut t = SpeakerTracker::new(AUTO);
        let first: Vec<_> = (0..8).map(|i| window(0, i)).collect();
        assert!(t.add(1, first).iter().all(|t| t.speaker == 0));
        // Segunda persona, muy breve: aún no hay base para separarla.
        let turns = t.add(2, vec![window(1, 0)]);
        let piece = Piece { start: 0.0, end: 1.0, text: "sí".into(), speaker: Some(turns[0].speaker) };
        assert_eq!(piece.speaker, Some(0));
        t.track_line(10, 2, &piece);
        t.track_line(11, 2, &Piece { speaker: None, ..piece });
        assert!(t.corrections().is_empty());
        // Cuando vuelve a hablar, la línea anterior se corrige una sola vez.
        assert!(t.add(3, (0..5).map(|i| window(1, i)).collect()).iter().all(|t| t.speaker == 1));
        assert_eq!(t.corrections(), [Correction { line: 10, speaker: 1, also: None }]);
        assert!(t.corrections().is_empty());
        assert!(t.add(4, vec![]).is_empty());
    }

    #[test]
    fn identities_are_stable() {
        assert_eq!(keep_identities(&[], vec![0, 1]), [0, 1]);
        assert_eq!(keep_identities(&[0, 0, 1], vec![1, 1, 0, 0]), [0, 0, 1, 1]);
        assert_eq!(keep_identities(&[0, 0, 0], vec![0, 1, 1, 2]), [1, 0, 0, 2]);
    }

    #[test]
    fn dominant_speaker_needs_turns() {
        assert_eq!(dominant(&[], 0.0, 1.0), None);
        assert_eq!(dominant(&[turn(0.0, 1.0, 4), turn(1.0, 5.0, 2)], 0.0, 4.0), Some(2));
    }
}
