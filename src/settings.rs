//! Preferencias que se conservan entre ejecuciones.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const FILE: &str = "ajustes.json";
/// Vida máxima de una huella de voz que no se vuelve a oír.
pub const MAX_VOICE_DAYS: u8 = 7;

/// Cuándo trabaja el modelo de resúmenes respecto a la transcripción.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SummaryTiming {
    /// A la vez que se transcribe: el resumen sale antes, con ambos modelos en memoria.
    #[default]
    Parallel,
    /// Después de transcribir y con la memoria de Whisper ya liberada.
    Serial,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub voice_memory: bool,
    /// Días sin volver a oír una voz tras los que se borra su huella.
    pub voice_days: u8,
    pub summary: bool,
    pub summary_model: String,
    pub summary_timing: SummaryTiming,
    /// Carpeta de los modelos, o `None` para la de por defecto.
    pub models_dir: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            voice_memory: false,
            voice_days: MAX_VOICE_DAYS,
            summary: false,
            summary_model: crate::llm::MODELS[0].id.into(),
            summary_timing: SummaryTiming::default(),
            models_dir: None,
        }
    }
}

impl Settings {
    /// Un archivo ausente o dañado equivale a los valores por defecto (todo desactivado).
    pub fn load(dir: &Path) -> Self {
        let mut settings: Self = std::fs::read(dir.join(FILE)).ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        settings.voice_days = settings.voice_days.clamp(1, MAX_VOICE_DAYS);
        settings
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        crate::paths::write_private(&dir.join(FILE), &serde_json::to_vec_pretty(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_is_off_by_default_and_the_limit_is_a_week() {
        let dir = tempfile::tempdir().unwrap();
        let fresh = Settings::load(dir.path());
        assert!(!fresh.voice_memory && !fresh.summary);
        assert_eq!(fresh.summary_timing, SummaryTiming::Parallel);

        let mut s = Settings { voice_memory: true, summary_timing: SummaryTiming::Serial, models_dir: Some("/otro".into()), ..fresh.clone() };
        s.save(dir.path()).unwrap();
        assert_eq!(Settings::load(dir.path()), s);

        s.voice_days = 90; // editado a mano
        s.save(dir.path()).unwrap();
        assert_eq!(Settings::load(dir.path()).voice_days, 7);
        std::fs::write(dir.path().join(FILE), "{roto").unwrap();
        assert_eq!(Settings::load(dir.path()), fresh);
    }
}
