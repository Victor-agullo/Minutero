//! Ayuda para capturar el audio del sistema (lo que suena por los altavoces).

use crate::capture;
use crate::data::DeviceInfo;

#[derive(Debug, Clone, PartialEq)]
pub enum LoopbackStatus {
    Available,
    RequiresSetup,
}

#[derive(Debug, Clone)]
pub struct LoopbackInfo {
    pub status: LoopbackStatus,
    pub message: String,
    pub instructions: Vec<String>,
    pub loopback_devices: Vec<DeviceInfo>,
}

pub fn check_loopback_status() -> LoopbackInfo {
    describe(std::env::consts::OS, capture::output_devices())
}

fn describe(os: &str, devices: Vec<DeviceInfo>) -> LoopbackInfo {
    let available = !devices.is_empty();
    let instructions: &[&str] = match (os, available) {
        ("macos", _) => &[
            "macOS 14.6 o posterior: elige tu salida de audio como fuente de tipo SALIDA.",
            "La primera vez, macOS pedirá permiso para grabar el audio del sistema.",
            "",
            "En versiones anteriores hace falta un dispositivo virtual:",
            "  1. Instala BlackHole 2ch: https://github.com/ExistentialAudio/BlackHole",
            "  2. En 'Configuración de Audio MIDI' crea un 'Dispositivo de salida múltiple'",
            "     con tu salida habitual + BlackHole, y úsalo como salida del sistema",
            "  3. Añade BlackHole como fuente de tipo ENTRADA",
        ],
        (_, true) => &["Úsalos en Configuración como fuentes de tipo SALIDA."],
        ("windows", false) => &[
            "Windows no informa de ninguna salida de audio activa.",
            "Conecta unos altavoces o auriculares y pulsa 'Actualizar Dispositivos'.",
        ],
        _ => &[
            "Comprueba que el servidor de audio funciona y que hay una salida activa:",
            "  pactl list sinks short",
            "",
            "Si falta el comando pactl, instala el paquete pulseaudio-utils.",
        ],
    };
    LoopbackInfo {
        status: if available { LoopbackStatus::Available } else { LoopbackStatus::RequiresSetup },
        message: if available {
            format!("✅ {} salidas de audio que se pueden capturar", devices.len())
        } else {
            "⚠️ No se detecta ninguna salida de audio que capturar".into()
        },
        instructions: instructions.iter().map(|s| s.to_string()).collect(),
        loopback_devices: devices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explains_each_platform() {
        let device = DeviceInfo { id: 0, name: "Altavoces".into(), technical_name: None };
        for os in ["linux", "windows", "macos"] {
            let none = describe(os, vec![]);
            assert_eq!(none.status, LoopbackStatus::RequiresSetup);
            let some = describe(os, vec![device.clone()]);
            assert_eq!(some.status, LoopbackStatus::Available);
            assert!(some.message.contains('1'));
            assert!(!none.instructions.is_empty() && !some.instructions.is_empty());
        }
        let _ = check_loopback_status();
    }
}
