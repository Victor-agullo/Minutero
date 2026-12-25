#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use anyhow::Result;
use eframe::egui;
use transcriptor::ui::TranscriptorApp;

fn main() -> Result<()> {
    // Los instaladores ejecutan `--version` para comprobar que el binario
    // arranca en este equipo (bibliotecas presentes, CPU compatible…).
    if std::env::args().any(|a| a == "--version") {
        println!("transcriptor {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    // Silenciar mensajes de ALSA que no son errores reales (en Linux se captura
    // con PulseAudio/PipeWire).
    // SAFETY: todavía no se ha creado ningún hilo.
    #[cfg(target_os = "linux")]
    unsafe {
        std::env::set_var("ALSA_CONFIG_PATH", "/dev/null");
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([700.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Minutador de Transcripción Multicanal",
        options,
        Box::new(|_cc| Ok(Box::new(TranscriptorApp::default()))),
    )
    .map_err(|e| anyhow::anyhow!("Error en eframe: {e:?}"))
}
