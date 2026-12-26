//! Captura de audio, independiente de la plataforma.
//!
//! - Linux: PulseAudio/PipeWire mediante `parecord`.
//! - Windows y macOS: cpal (WASAPI / CoreAudio), incluida la captura directa de
//!   lo que suena por los altavoces.

use std::any::Any;
use std::sync::mpsc::Receiver;

#[cfg(not(target_os = "linux"))]
pub use crate::capture_cpal::{input_devices, open, output_devices};
#[cfg(target_os = "linux")]
pub use crate::capture_pulse::{input_devices, open, output_devices};

/// Captura en marcha. El audio se acumula en `rx`, así que nada se pierde
/// aunque la transcripción vaya más lenta que el tiempo real.
pub struct Capture {
    pub rx: Receiver<Vec<f32>>,
    pub rate: u32,
    pub channels: usize,
    /// Mantiene viva la captura; al soltarlo se detiene y se cierra `rx`.
    pub guard: Box<dyn Any>,
}
