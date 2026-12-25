//! Descarga de los modelos (Whisper y embeddings de voz).

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use std::io::Write;
use std::path::{Path, PathBuf};
use tokio::runtime::Runtime;

/// Wespeaker ResNet293-LM, entrenado con VoxCeleb (~115 MB).
pub const SPEAKER_MODEL_URL: &str =
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx";
pub const SPEAKER_MODEL_FILE: &str = "speaker_embedding.onnx";
const WHISPER_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";

/// Modelos Whisper que ofrece la interfaz: (nombre, descripción).
pub const WHISPER_MODELS: [(&str, &str); 4] = [
    ("small", "Small    (~490 MB, rápido)"),
    ("medium", "Medium   (~1.5 GB)"),
    ("large-v3-turbo", "Large-v3 Turbo (~1.6 GB, recomendado)"),
    ("large-v3", "Large-v3 (~3.1 GB, máx. calidad)"),
];

pub fn whisper_file(model: &str) -> String {
    format!("ggml-{model}.bin")
}

/// Modelo inicial: el mejor que ya esté descargado o, si no hay ninguno, Turbo.
pub fn default_whisper_model(models_dir: &Path) -> String {
    WHISPER_MODELS.iter().rev()
        .map(|(name, _)| *name)
        .find(|name| models_dir.join(whisper_file(name)).is_file())
        .unwrap_or("large-v3-turbo")
        .to_string()
}

pub fn ensure_whisper(dir: &Path, model: &str, status: &dyn Fn(String)) -> Result<PathBuf> {
    let file = whisper_file(model);
    ensure(dir, &file, &format!("{WHISPER_BASE_URL}/{file}"), status)
}

pub fn ensure_speaker_model(dir: &Path, status: &dyn Fn(String)) -> Result<PathBuf> {
    ensure(dir, SPEAKER_MODEL_FILE, SPEAKER_MODEL_URL, status)
}

/// Devuelve la ruta del modelo, descargándolo si no existe.
///
/// Se descarga en un `.part` que solo se renombra al terminar: una descarga
/// interrumpida nunca deja un modelo corrupto que parezca válido.
pub fn ensure(dir: &Path, file: &str, url: &str, status: &dyn Fn(String)) -> Result<PathBuf> {
    let path = dir.join(file);
    if path.is_file() {
        return Ok(path);
    }
    std::fs::create_dir_all(dir).with_context(|| format!("No se pudo crear {}", dir.display()))?;
    let part = dir.join(format!("{file}.{}.part", std::process::id()));
    let result = Runtime::new()?.block_on(download(url, &part, file, status));
    if let Err(e) = result {
        let _ = std::fs::remove_file(&part);
        return Err(e.context(format!(
            "No se pudo descargar {url}\nPuedes descargarlo a mano y guardarlo como {}", path.display()
        )));
    }
    std::fs::rename(&part, &path)?;
    Ok(path)
}

async fn download(url: &str, dest: &Path, name: &str, status: &dyn Fn(String)) -> Result<()> {
    status(format!("📥 Descargando {name}..."));
    let response = reqwest::get(url).await?.error_for_status()?;
    let total = response.content_length();
    let mut file = std::fs::File::create(dest)?;
    let mut stream = response.bytes_stream();
    let (mut done, mut last_percent) = (0u64, 0);

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk)?;
        done += chunk.len() as u64;
        let percent = done * 100 / total.unwrap_or(u64::MAX).max(1);
        if percent > last_percent {
            last_percent = percent;
            status(format!("📥 Descargando {name}: {percent}% de {} MB", total.unwrap_or(0) / 1_000_000));
        }
    }
    file.sync_all()?;
    if done == 0 {
        bail!("el servidor devolvió un archivo vacío");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::io::Read;
    use std::net::TcpListener;

    /// Servidor HTTP mínimo que responde una sola vez con `response`.
    fn serve(response: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.read(&mut [0; 4096]);
            let _ = s.write_all(&response);
        });
        format!("http://{addr}/m")
    }

    fn http(status: &str, declared: usize, body: &[u8]) -> Vec<u8> {
        let mut r = format!("HTTP/1.1 {status}\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n").into_bytes();
        r.extend_from_slice(body);
        r
    }

    fn files(dir: &Path) -> usize {
        std::fs::read_dir(dir).unwrap().count()
    }

    #[test]
    fn downloads_once_and_reports_progress() {
        let dir = tempfile::tempdir().unwrap();
        let log = RefCell::new(vec![]);
        let url = serve(http("200 OK", 5, b"hello"));
        let p = ensure(dir.path(), "m.bin", &url, &|s| log.borrow_mut().push(s)).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"hello");
        assert!(log.borrow().last().unwrap().contains("100%"));
        // Segunda vez: ya existe, no toca la red.
        assert_eq!(ensure(dir.path(), "m.bin", "http://invalid.invalid", &|_| ()).unwrap(), p);
        assert_eq!(files(dir.path()), 1);
    }

    #[test]
    fn failed_downloads_leave_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        for response in [
            http("404 Not Found", 0, b""),
            http("200 OK", 0, b""),
            http("200 OK", 1000, b"cortado"),
        ] {
            let err = ensure(dir.path(), "m.bin", &serve(response), &|_| ()).unwrap_err();
            assert!(format!("{err:?}").contains("a mano"));
            assert_eq!(files(dir.path()), 0);
        }
    }

    #[test]
    fn unwritable_directory_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f");
        std::fs::write(&file, "").unwrap();
        assert!(ensure(&file, "m.bin", "http://x", &|_| ()).is_err());
    }

    #[test]
    fn known_models_resolve_locally() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(default_whisper_model(dir.path()), "large-v3-turbo");
        for f in ["ggml-small.bin", SPEAKER_MODEL_FILE] {
            std::fs::write(dir.path().join(f), "x").unwrap();
        }
        assert_eq!(default_whisper_model(dir.path()), "small");
        assert!(ensure_whisper(dir.path(), "small", &|_| ()).unwrap().ends_with("ggml-small.bin"));
        assert!(ensure_speaker_model(dir.path(), &|_| ()).unwrap().ends_with(SPEAKER_MODEL_FILE));
    }
}
