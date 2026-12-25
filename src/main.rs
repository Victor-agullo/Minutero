#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use anyhow::Result;
use eframe::egui;
use transcriptor::paths::Env;
use transcriptor::ui::TranscriptorApp;
use transcriptor::voiceprints;

fn main() -> Result<()> {
    // Los instaladores ejecutan `--version` para comprobar que el binario
    // arranca en este equipo (bibliotecas presentes, CPU compatible…).
    if std::env::args().any(|a| a == "--version") {
        println!("transcriptor {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }

    // Permiso con el que Linux pide la contraseña para leer las huellas de voz.
    if std::env::args().any(|a| a == "--polkit-policy") {
        print!("{}", voiceprints::POLKIT_POLICY);
        return Ok(());
    }

    // El desinstalador no debe dejar datos biométricos en el equipo.
    if std::env::args().any(|a| a == "--forget-voices") {
        return voiceprints::system_book(&Env::current().data_dir()).forget_all();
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
