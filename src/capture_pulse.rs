//! Captura en Linux con las utilidades de PulseAudio (también sirven con PipeWire).

use anyhow::{Context, Result, anyhow, bail};
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::channel;

use crate::capture::Capture;
use crate::data::{DeviceInfo, InterlocutorProfile, WHISPER_SAMPLE_RATE};

const PACTL: &str = "pactl";
const PARECORD: &str = "parecord";

pub fn input_devices() -> Vec<DeviceInfo> {
    devices(PACTL, false)
}

/// Monitores de las salidas: capturan lo que suena por los altavoces.
pub fn output_devices() -> Vec<DeviceInfo> {
    devices(PACTL, true)
}

pub fn open(profile: &InterlocutorProfile) -> Result<Capture> {
    open_with(PACTL, PARECORD, profile)
}

/// Ejecuta `pactl list sources`. Con `LC_ALL=C`, porque la salida se traduce
/// («Description:» → «Descripción:») y no se podría interpretar.
fn list_sources(pactl: &str) -> Result<Vec<(String, String)>> {
    let out = Command::new(pactl).args(["list", "sources"]).env("LC_ALL", "C").output()
        .context("No se pudo ejecutar pactl. Instala el paquete pulseaudio-utils")?;
    Ok(parse_sources(&String::from_utf8_lossy(&out.stdout)))
}

/// Extrae pares (nombre técnico, descripción).
fn parse_sources(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in text.lines().map(str::trim) {
        if let Some(name) = line.strip_prefix("Name: ") {
            out.push((name.into(), name.into()));
        } else if let (Some(desc), Some(last)) = (line.strip_prefix("Description: "), out.last_mut()) {
            last.1 = desc.into();
        }
    }
    out
}

fn devices(pactl: &str, monitors: bool) -> Vec<DeviceInfo> {
    list_sources(pactl).unwrap_or_default().into_iter()
        .filter(|(name, _)| name.ends_with(".monitor") == monitors)
        .enumerate()
        .map(|(id, (technical, name))| DeviceInfo { id, name, technical_name: Some(technical) })
        .collect()
}

struct Recorder(Child);

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn open_with(pactl: &str, parecord: &str, profile: &InterlocutorProfile) -> Result<Capture> {
    let device = profile.technical_name.as_deref()
        .ok_or_else(|| anyhow!("Dispositivo sin nombre técnico. Vuelve a elegirlo en Configuración."))?;
    let sources = list_sources(pactl)?;
    if !sources.iter().any(|(name, _)| name == device) {
        let names: Vec<_> = sources.iter().map(|(n, _)| n.as_str()).collect();
        bail!("Dispositivo '{device}' no encontrado.\n\nDisponibles:\n{}", names.join("\n"));
    }

    let mut child = Command::new(parecord)
        .args(["--device", device, "--channels", "1", "--format", "s16le", "--raw", "--latency-msec", "100"])
        .args(["--rate", &WHISPER_SAMPLE_RATE.to_string()])
        .stdout(Stdio::piped())
        .spawn()
        .context("No se pudo ejecutar parecord. Instala el paquete pulseaudio-utils")?;
    let mut stdout = child.stdout.take().context("parecord no tiene salida")?;

    // Hilo lector: vacía la tubería sin esperar a la transcripción. Si se
    // llenara, parecord descartaría audio.
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut pending: Vec<u8> = Vec::new();
        while let Ok(n @ 1..) = stdout.read(&mut buf) {
            pending.extend_from_slice(&buf[..n]);
            let whole = pending.len() / 2 * 2;
            let samples = pending.drain(..whole).collect::<Vec<u8>>()
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect();
            if tx.send(samples).is_err() {
                break;
            }
        }
    });

    Ok(Capture { rx, rate: WHISPER_SAMPLE_RATE, channels: 1, guard: Box::new(Recorder(child)) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::SourceType;
    use std::path::Path;

    fn script(dir: &Path, name: &str, body: &str) -> String {
        // Lo escribe otro proceso: si lo escribiera este, un `fork` simultáneo de
        // otra prueba heredaría el archivo abierto y no se podría ejecutar.
        let path = dir.join(name);
        let ok = Command::new("sh")
            .args(["-c", r#"printf '#!/bin/sh\n%s\n' "$1" > "$0" && chmod +x "$0""#]).arg(&path).arg(body)
            .status().unwrap();
        assert!(ok.success());
        path.to_string_lossy().into_owned()
    }

    const LIST: &str = r#"[ "$LC_ALL" = C ] || exit 1
cat <<X
Source #1
	Name: alsa_output.pci.monitor
	Description: Monitor of Altavoces
Source #2
	Name: bluez_input.AA
	Description: Auriculares
X"#;

    fn profile(device: Option<&str>) -> InterlocutorProfile {
        InterlocutorProfile {
            id: 0, device_id: 0, source_type: SourceType::Input, name: "Ana".into(),
            is_active: true, technical_name: device.map(Into::into),
        }
    }

    #[test]
    fn lists_microphones_and_monitors() {
        let dir = tempfile::tempdir().unwrap();
        let pactl = script(dir.path(), "pactl", LIST);
        let mics = devices(&pactl, false);
        assert_eq!(mics.len(), 1);
        assert_eq!((mics[0].name.as_str(), mics[0].technical_name.as_deref()), ("Auriculares", Some("bluez_input.AA")));
        assert_eq!(devices(&pactl, true)[0].name, "Monitor of Altavoces");
        assert!(devices("/no/existe", false).is_empty());
        // Con las herramientas reales (si las hay) no debe fallar.
        let _ = (input_devices(), output_devices());
        assert!(open(&profile(None)).is_err());
    }

    #[test]
    fn records_samples_split_across_reads() {
        let dir = tempfile::tempdir().unwrap();
        let pactl = script(dir.path(), "pactl", LIST);
        // 0x4000 = 0,5 en dos lecturas de un byte y luego 0xC000 = -0,5.
        let rec = script(dir.path(), "parecord", r"printf '\000'; sleep 0.2; printf '\100\000\300'");
        let c = open_with(&pactl, &rec, &profile(Some("bluez_input.AA"))).unwrap();
        let samples: Vec<f32> = c.rx.iter().flatten().collect();
        assert_eq!(samples, [0.5, -0.5]);
        assert_eq!((c.rate, c.channels), (16000, 1));
    }

    #[test]
    fn dropping_the_receiver_or_guard_stops_recording() {
        let dir = tempfile::tempdir().unwrap();
        let pactl = script(dir.path(), "pactl", LIST);
        let rec = script(dir.path(), "parecord", "exec cat /dev/zero");
        let Capture { rx, guard, .. } = open_with(&pactl, &rec, &profile(Some("bluez_input.AA"))).unwrap();
        rx.recv().unwrap();
        drop(guard);
        while rx.recv().is_ok() {}
        let c = open_with(&pactl, &rec, &profile(Some("bluez_input.AA"))).unwrap();
        drop(c.rx);
        std::thread::sleep(std::time::Duration::from_millis(100));
    }

    #[test]
    fn reports_missing_devices_and_tools() {
        let dir = tempfile::tempdir().unwrap();
        let pactl = script(dir.path(), "pactl", LIST);
        let fail = |p: &str, r: &str, d| open_with(p, r, &profile(d)).err().unwrap().to_string();
        assert!(fail(&pactl, "x", None).contains("nombre técnico"));
        assert!(fail(&pactl, "x", Some("otro")).contains("bluez_input.AA"));
        assert!(fail("/no/existe", "x", Some("otro")).contains("pulseaudio-utils"));
        assert!(fail(&pactl, "/no/existe", Some("bluez_input.AA")).contains("parecord"));
    }
}
