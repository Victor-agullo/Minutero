//! Transcriptor: transcripción local multicanal con identificación de hablantes.

pub mod asr;
pub mod audio;
pub mod capture;
#[cfg(any(not(target_os = "linux"), test))]
mod capture_cpal;
#[cfg(target_os = "linux")]
mod capture_pulse;
pub mod data;
pub mod diarize;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod glibc_compat;
pub mod llm;
pub mod models;
pub mod overlap;
pub mod paths;
pub mod resample;
pub mod segmenter;
pub mod settings;
pub mod summary;
pub mod system_audio;
pub mod turns;
pub mod ui;
pub mod video;
pub mod voice_memory;
pub mod voiceprints;
