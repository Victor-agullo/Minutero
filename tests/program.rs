//! El ejecutable, tal como lo lanzan los instaladores y el usuario.

use std::process::Command;

fn program() -> Command {
    Command::new(env!("CARGO_BIN_EXE_transcriptor"))
}

#[test]
fn version_works_without_a_desktop() {
    let out = program().arg("--version").env_remove("DISPLAY").env_remove("WAYLAND_DISPLAY").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn installer_options() {
    let out = program().arg("--polkit-policy").output().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("auth_self"));
}

/// Aunque no se pueda acceder al almacén de claves, el archivo de huellas desaparece.
#[test]
#[cfg(target_os = "linux")]
fn uninstalling_deletes_the_voiceprints() {
    let home = tempfile::tempdir().unwrap();
    let file = home.path().join("voces.cifrado");
    std::fs::write(&file, "{}").unwrap();
    let out = program().arg("--forget-voices")
        .env("MINUTERO_HOME", home.path())
        .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/no/existe")
        .output().unwrap();
    assert!(!out.status.success() && !file.exists());
}

/// Sin escritorio la ventana no puede abrirse: debe terminar con un error, no colgarse.
#[test]
#[cfg(target_os = "linux")]
fn missing_desktop_is_an_error() {
    let out = program()
        .env_remove("DISPLAY").env_remove("WAYLAND_DISPLAY").env_remove("WAYLAND_SOCKET")
        .output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("eframe"));
}
