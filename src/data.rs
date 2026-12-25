use std::sync::mpsc::Sender;

use crate::diarize::{Correction, SpeakerVoice};

pub const WHISPER_SAMPLE_RATE: u32 = 16000;

// ── Tipos de fuente de audio ──────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub enum SourceType {
    Input,
    Output,
}

// ── Dispositivos ──────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub struct DeviceInfo {
    pub id: usize,
    pub name: String,
    pub technical_name: Option<String>,
}

// ── Perfil de interlocutor ────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub struct InterlocutorProfile {
    pub id: usize,
    pub device_id: usize,
    pub source_type: SourceType,
    pub name: String,
    pub is_active: bool,
    pub technical_name: Option<String>,
}

// ── Configuración de idioma ───────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub struct LanguageConfig {
    pub source_lang: Option<&'static str>,
    pub translate_to_english: bool,
}

impl Default for LanguageConfig {
    fn default() -> Self {
        Self {
            source_lang: Some("en"),
            translate_to_english: false,
        }
    }
}

impl LanguageConfig {
    pub fn source_label(&self) -> &'static str {
        match self.source_lang {
            None => "Auto",
            Some("en") => "English",
            Some("es") => "Español",
            Some("fr") => "Français",
            Some("de") => "Deutsch",
            Some("it") => "Italiano",
            Some("pt") => "Português",
            Some("zh") => "Chino",
            Some("ja") => "Japonés",
            Some(other) => other,
        }
    }

    pub fn dest_label(&self) -> &'static str {
        if self.translate_to_english {
            "English (traducir)"
        } else {
            "Original (sin traducción)"
        }
    }
}

pub const SOURCE_LANGUAGES: &[(&str, Option<&'static str>)] = &[
    ("Auto (detectar)", None),
    ("English",         Some("en")),
    ("Español",         Some("es")),
    ("Français",        Some("fr")),
    ("Deutsch",         Some("de")),
    ("Italiano",        Some("it")),
    ("Português",       Some("pt")),
    ("Chino",           Some("zh")),
    ("Japonés",         Some("ja")),
];

// ── Configuración de diarización ──────────────────────────────────────────

#[derive(Clone, Debug, PartialEq)]
pub enum DiarizeMode {
    /// Auto-detección: clustering con umbral de similitud coseno.
    Auto,
    /// Manual: el usuario indica cuántos hablantes hay.
    Manual,
}

#[derive(Clone, Debug)]
pub struct DiarizeConfig {
    pub enabled: bool,
    pub mode: DiarizeMode,
    /// Nº de hablantes (solo en modo Manual).
    pub num_speakers: usize,
    /// Similitud a partir de la cual dos voces son la misma (solo en modo Auto).
    pub threshold: f32,
}

impl Default for DiarizeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: DiarizeMode::Auto,
            num_speakers: 2,
            threshold: crate::diarize::DEFAULT_COSINE_THRESHOLD,
        }
    }
}

// ── Información de hablante (editable por el usuario) ─────────────────────

#[derive(Clone, Debug)]
pub struct SpeakerInfo {
    pub id: usize,
    /// Etiqueta editable ("Speaker 0" por defecto, renombrable).
    pub label: String,
    /// Color RGB.
    pub color: (u8, u8, u8),
    /// El nombre lo ha puesto el programa al reconocer la voz.
    pub recognized: bool,
}

/// Paleta de colores distinguibles para hablantes.
pub const SPEAKER_COLORS: [(u8, u8, u8); 8] = [
    ( 66, 133, 244), // Azul
    (234,  67,  53), // Rojo
    ( 52, 168,  83), // Verde
    (251, 188,   4), // Ámbar
    (171,  71, 188), // Púrpura
    (255, 112,  67), // Naranja
    (  0, 172, 193), // Cian
    (124, 179,  66), // Verde claro
];

impl SpeakerInfo {
    pub fn new(id: usize) -> Self {
        let color = SPEAKER_COLORS[id % SPEAKER_COLORS.len()];
        Self {
            id,
            label: format!("Speaker {}", id + 1),
            color,
            recognized: false,
        }
    }

    /// Conserva el nombre provisional («Speaker 1»).
    pub fn is_unnamed(&self) -> bool {
        self.label == Self::new(self.id).label
    }

    /// El usuario le ha puesto nombre.
    pub fn is_named(&self) -> bool {
        !self.recognized && !self.label.trim().is_empty() && !self.is_unnamed()
    }
}

/// «Ana», o «Ana + Luis» si hablan a la vez.
pub fn speaker_names(speakers: &[SpeakerInfo], speaker: Option<usize>, also: Option<usize>) -> Option<String> {
    let name = |id: Option<usize>| id.and_then(|id| speakers.get(id)).map(|s| s.label.as_str());
    let first = name(speaker)?;
    Some(match name(also) {
        Some(second) => format!("{first} + {second}"),
        None => first.into(),
    })
}

// ── Segmento de transcripción (con speaker) ──────────────────────────────

#[derive(Clone, Debug)]
pub struct TranscriptSegment {
    /// Marca de tiempo formateada ("00:15", "01:23:45").
    pub timestamp: String,
    /// Tiempo de inicio en segundos (para timeline).
    #[allow(dead_code)]
    pub time_secs: f64,
    /// Duración estimada en segundos.
    #[allow(dead_code)]
    pub duration_secs: f64,
    /// Texto transcrito.
    pub text: String,
    /// ID de hablante (None si la diarización está desactivada).
    pub speaker_id: Option<usize>,
    /// Segunda persona que habla a la vez.
    pub also: Option<usize>,
}

/// Línea de la transcripción en vivo.
#[derive(Clone, Debug)]
pub struct LiveLine {
    pub id: u64,
    /// Nombre de la fuente de audio (interlocutor configurado).
    pub name: String,
    pub text: String,
    pub speaker_id: Option<usize>,
    /// Segunda persona que habla a la vez.
    pub also: Option<usize>,
}

// ── Entrada de timeline de diarización ────────────────────────────────────

#[derive(Clone, Debug)]
pub struct TimelineEntry {
    pub start_secs: f64,
    pub end_secs: f64,
    pub speaker_id: usize,
}

// ── Mensajes de comunicación audio → UI ───────────────────────────────────

pub enum AudioMessage {
    Status(String),
    Line {
        id: u64,
        name: String,
        text: String,
        speaker_id: Option<usize>,
        also: Option<usize>,
    },
    /// Correcciones de hablante sobre líneas ya enviadas.
    Speakers(Vec<Correction>),
    /// Voz media de cada hablante hasta ahora.
    Voices(Vec<SpeakerVoice>),
    Error(String),
    /// Se ha transcrito todo el audio y liberado la memoria; no llegarán más mensajes.
    Finished,
}

// ── Mensajes de comunicación vídeo → UI ───────────────────────────────────

pub enum VideoMessage {
    Status(String),
    Progress(f32),
    /// Segmento transcrito con speaker asignado.
    Segment {
        timestamp: String,
        time_secs: f64,
        duration_secs: f64,
        text: String,
        speaker_id: Option<usize>,
        also: Option<usize>,
    },
    /// Voz media de cada hablante.
    Voices(Vec<SpeakerVoice>),
    /// Timeline de diarización (para la visualización).
    Timeline {
        entries: Vec<TimelineEntry>,
        num_speakers: usize,
        total_duration: f64,
    },
    /// Archivo transcrito y memoria liberada.
    Done,
    Error(String),
    /// Aviso de diarización — se muestra persistentemente, no lo sobreescribe el progreso de Whisper.
    DiarizeWarning(String),
}

// ── Navegación ────────────────────────────────────────────────────────────

#[derive(Debug, PartialEq, Eq)]
pub enum View {
    Transcription,
    Video,
    Settings,
}

// ── Alias ─────────────────────────────────────────────────────────────────

pub type UiSender = Sender<AudioMessage>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_labels() {
        let label = |source_lang, translate_to_english| {
            let c = LanguageConfig { source_lang, translate_to_english };
            (c.source_label(), c.dest_label())
        };
        for (_, code) in SOURCE_LANGUAGES {
            assert!(!label(*code, false).0.is_empty());
        }
        assert_eq!(label(Some("es"), false), ("Español", "Original (sin traducción)"));
        assert_eq!(label(Some("ru"), true), ("ru", "English (traducir)"));
        assert_eq!(LanguageConfig::default().source_label(), "English");
    }

    #[test]
    fn speakers_get_distinct_colors() {
        assert_eq!(SpeakerInfo::new(0).label, "Speaker 1");
        assert_ne!(SpeakerInfo::new(0).color, SpeakerInfo::new(1).color);
        assert_eq!(SpeakerInfo::new(8).color, SpeakerInfo::new(0).color);

        let mut speakers = vec![SpeakerInfo::new(0), SpeakerInfo::new(1)];
        assert!(!speakers[0].is_named());
        speakers[0].label = "Ana".into();
        assert!(speakers[0].is_named());
        assert_eq!(speaker_names(&speakers, Some(0), Some(1)).unwrap(), "Ana + Speaker 2");
        assert_eq!(speaker_names(&speakers, Some(0), None).unwrap(), "Ana");
        assert!(speaker_names(&speakers, None, Some(1)).is_none());
    }
}
