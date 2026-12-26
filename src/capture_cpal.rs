//! Captura con cpal (WASAPI en Windows, CoreAudio en macOS).
//!
//! Abrir un dispositivo de *salida* como entrada captura lo que suena por él:
//! no hace falta «Mezcla estéreo» ni un cable virtual (en macOS, desde la 14.6).

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, Sample, SampleFormat, SizedSample, StreamConfig};
use std::sync::mpsc::{Sender, channel};

use crate::capture::Capture;
use crate::data::{DeviceInfo, InterlocutorProfile, SourceType};

fn device_name(device: &Device) -> Option<String> {
    device.description().ok().map(|d| d.name().to_string())
}

fn list(source: &SourceType) -> Vec<Device> {
    let host = cpal::default_host();
    match source {
        SourceType::Input => host.input_devices().map(Iterator::collect),
        SourceType::Output => host.output_devices().map(Iterator::collect),
    }
    .unwrap_or_default()
}

fn describe(devices: &[Device]) -> Vec<DeviceInfo> {
    devices.iter().filter_map(device_name).enumerate()
        .map(|(id, name)| DeviceInfo { id, name: name.clone(), technical_name: Some(name) })
        .collect()
}

pub fn input_devices() -> Vec<DeviceInfo> {
    describe(&list(&SourceType::Input))
}

pub fn output_devices() -> Vec<DeviceInfo> {
    describe(&list(&SourceType::Output))
}

pub fn open(profile: &InterlocutorProfile) -> Result<Capture> {
    let name = profile.technical_name.as_deref()
        .ok_or_else(|| anyhow!("Dispositivo sin nombre técnico. Vuelve a elegirlo en Configuración."))?;
    let device = list(&profile.source_type).into_iter()
        .find(|d| device_name(d).as_deref() == Some(name))
        .ok_or_else(|| anyhow!("Dispositivo '{name}' no encontrado. Comprueba que sigue conectado."))?;

    let config = match profile.source_type {
        SourceType::Input => device.default_input_config(),
        SourceType::Output => device.default_output_config(),
    }
    .with_context(|| format!("No se pudo leer la configuración de '{name}'"))?;
    start(&device, config.sample_format(), config.into())
}

fn start(device: &Device, format: SampleFormat, config: StreamConfig) -> Result<Capture> {
    let (rate, channels) = (config.sample_rate, config.channels as usize);
    let (tx, rx) = channel();
    let stream = match format {
        SampleFormat::F32 => stream::<f32>(device, config, tx),
        SampleFormat::I16 => stream::<i16>(device, config, tx),
        SampleFormat::I32 => stream::<i32>(device, config, tx),
        other => bail!("Formato de audio no soportado: {other}"),
    }
    .context("No se pudo abrir el dispositivo. ¿Tiene la aplicación permiso para usar el micrófono?")?;
    Ok(Capture { rx, rate, channels, guard: Box::new(stream) })
}

fn report(err: cpal::Error) {
    eprintln!("Error en la captura: {err}");
}

fn stream<T>(device: &Device, config: StreamConfig, tx: Sender<Vec<f32>>) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let _ = tx.send(data.iter().map(|&s| f32::from_sample(s)).collect());
        },
        report,
        None,
    )?;
    stream.play()?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(source_type: SourceType, name: Option<&str>) -> InterlocutorProfile {
        InterlocutorProfile {
            id: 0, device_id: 0, source_type, name: "Ana".into(), is_active: true,
            technical_name: name.map(Into::into),
        }
    }

    fn error(source_type: SourceType, name: Option<&str>) -> String {
        format!("{:#}", open(&profile(source_type, name)).err().unwrap())
    }

    #[test]
    fn unknown_devices_are_explained() {
        report(cpal::Error::new(cpal::ErrorKind::Other));
        assert!(error(SourceType::Input, None).contains("nombre técnico"));
        assert!(error(SourceType::Output, Some("no existe")).contains("no encontrado"));
    }

    /// En Linux usa los dispositivos simulados de `tests/fixtures/asound.conf`.
    #[test]
    #[cfg(target_os = "linux")]
    fn captures_from_a_device() {
        let inputs = input_devices();
        assert!(!inputs.is_empty() && !output_devices().is_empty());
        let name = inputs[0].technical_name.clone();
        for source in [SourceType::Input, SourceType::Output] {
            let c = open(&profile(source, name.as_deref())).unwrap();
            assert!(c.rate > 0 && c.channels > 0);
            assert!(c.rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap().iter().all(|s| *s == 0.0));
        }

        let device = &list(&SourceType::Input)[0];
        let config = StreamConfig { channels: 1, sample_rate: 16000, buffer_size: cpal::BufferSize::Default };
        for format in [SampleFormat::F32, SampleFormat::I16, SampleFormat::I32] {
            start(device, format, config).unwrap();
        }
        assert!(start(device, SampleFormat::U8, config).is_err());
        let none = StreamConfig { channels: 0, ..config };
        assert!(start(device, SampleFormat::F32, none).is_err());
    }
}
