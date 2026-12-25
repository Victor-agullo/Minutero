//! Descarga de los modelos (Whisper y embeddings de voz).

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use std::io::{Read, Write};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::runtime::Runtime;

/// Wespeaker ResNet293-LM, entrenado con VoxCeleb (~115 MB).
pub const SPEAKER_MODEL_URL: &str =
    "https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx";
pub const SPEAKER_MODEL_FILE: &str = "speaker_embedding.onnx";
/// Detector de voces superpuestas (pyannote segmentation 3.0, licencia MIT, 6 MB).
const OVERLAP_MODEL_URL: &str = "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/resolve/733a93b6473d019a773298e08cefa686894b1854/onnx/model.onnx";
const OVERLAP_MODEL_SHA256: &str = "057ee564753071c0b09b5b611648b50ac188d50846bff5f01e9f7bbf1591ea25";
pub const OVERLAP_MODEL_FILE: &str = "voces_superpuestas.onnx";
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

pub fn ensure_overlap_model(dir: &Path, status: &dyn Fn(String)) -> Result<PathBuf> {
    ensure_checked(
        dir, OVERLAP_MODEL_FILE, OVERLAP_MODEL_URL, Some(OVERLAP_MODEL_SHA256), status, &AtomicBool::new(false),
    )
}

/// Archivos de modelos que hay en `dir`, con su tamaño. Solo los de este programa.
pub fn downloaded(dir: &Path) -> Vec<(String, u64)> {
    WHISPER_MODELS.iter().map(|(name, _)| whisper_file(name))
        .chain([SPEAKER_MODEL_FILE.into(), OVERLAP_MODEL_FILE.into()])
        .chain(crate::llm::MODELS.iter().map(crate::llm::model_file))
        .filter_map(|f| {
            let info = std::fs::metadata(dir.join(&f)).ok().filter(|m| m.is_file())?;
            Some((f, info.len()))
        })
        .collect()
}

/// Mueve los modelos a otra carpeta, aunque esté en otro disco. Cada original se borra
/// solo cuando su copia está completa. Nunca sobrescribe un archivo distinto.
pub fn move_all(from: &Path, to: &Path, status: &dyn Fn(String)) -> Result<()> {
    let mut kept = Vec::new();
    for (file, size) in downloaded(from) {
        let (source, target) = (from.join(&file), to.join(&file));
        status(format!("Moviendo {file} ({} MB)...", size / 1_000_000));
        if target.exists() {
            if same_content(&source, &target)? {
                std::fs::remove_file(&source)?;
            } else {
                kept.push(file);
            }
        } else if std::fs::rename(&source, &target).is_err() {
            // En otro disco no se puede renombrar: hay que copiar.
            copy_then_remove(&source, &target, size)
                .with_context(|| format!("No se pudo mover {file}. El original sigue en {}", from.display()))?;
        }
    }
    if !kept.is_empty() {
        bail!("Ya había otra versión en la carpeta nueva. No se han tocado: {}", kept.join(", "));
    }
    Ok(())
}

fn copy_then_remove(source: &Path, target: &Path, size: u64) -> Result<()> {
    let part = target.with_extension("part");
    let copy = || -> Result<()> {
        let mut output = std::fs::File::create(&part)?;
        let copied = std::io::copy(&mut std::fs::File::open(source)?, &mut output)?;
        output.sync_all()?;
        anyhow::ensure!(copied == size, "la copia está incompleta");
        std::fs::rename(&part, target)?;
        Ok(())
    };
    copy().inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })?;
    std::fs::remove_file(source)?;
    Ok(())
}

fn same_content(a: &Path, b: &Path) -> Result<bool> {
    // La misma carpeta por dos caminos (enlaces): no hay copia que conservar.
    if std::fs::canonicalize(a)? == std::fs::canonicalize(b)? {
        return Ok(false);
    }
    let digest = |path: &Path| -> Result<_> {
        let (mut file, mut hash, mut block) = (std::fs::File::open(path)?, Sha256::new(), vec![0; 1 << 20]);
        loop {
            match file.read(&mut block)? {
                0 => return Ok(hash.finalize()),
                n => hash.update(&block[..n]),
            }
        }
    };
    Ok(std::fs::metadata(a)?.len() == std::fs::metadata(b)?.len() && digest(a)? == digest(b)?)
}

/// Devuelve la ruta del modelo, descargándolo si no existe.
pub fn ensure(dir: &Path, file: &str, url: &str, status: &dyn Fn(String)) -> Result<PathBuf> {
    ensure_checked(dir, file, url, None, status, &AtomicBool::new(false))
}

/// Como [`ensure`], pero comprueba el SHA-256 de lo descargado y se puede cancelar.
///
/// Se descarga en un `.part` que solo se renombra al terminar: una descarga
/// interrumpida nunca deja un modelo corrupto que parezca válido.
pub fn ensure_checked(
    dir: &Path, file: &str, url: &str, sha256: Option<&str>, status: &dyn Fn(String), stop: &AtomicBool,
) -> Result<PathBuf> {
    let path = dir.join(file);
    if path.is_file() {
        return Ok(path);
    }
    std::fs::create_dir_all(dir).with_context(|| format!("No se pudo crear {}", dir.display()))?;
    let part = dir.join(format!("{file}.{}.part", std::process::id()));
    let result = Runtime::new()?.block_on(async {
        tokio::select! {
            result = download(url, &part, file, sha256, status) => result,
            () = wait_for(stop) => bail!("descarga cancelada"),
        }
    });
    if let Err(e) = result {
        let _ = std::fs::remove_file(&part);
        return Err(e.context(format!(
            "No se pudo descargar {url}\nPuedes descargarlo a mano y guardarlo como {}", path.display()
        )));
    }
    std::fs::rename(&part, &path)?;
    Ok(path)
}

async fn wait_for(stop: &AtomicBool) {
    while !stop.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn download(
    url: &str, dest: &Path, name: &str, sha256: Option<&str>, status: &dyn Fn(String),
) -> Result<()> {
    status(format!("📥 Descargando {name}..."));
    let response = reqwest::get(url).await?.error_for_status()?;
    let total = response.content_length();
    let mut file = std::fs::File::create(dest)?;
    let mut stream = response.bytes_stream();
    let mut hash = Sha256::new();
    let (mut done, mut last_percent) = (0u64, 0);

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        file.write_all(&chunk)?;
        hash.update(&chunk);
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
    let actual: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if sha256.is_some_and(|expected| expected != actual) {
        bail!("el archivo recibido no es el esperado (SHA-256 {actual})");
    }
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::net::TcpListener;

    /// Servidor HTTP mínimo que responde una sola vez con `response`.
    pub fn serve(response: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let _ = s.read(&mut [0; 4096]);
            let _ = s.write_all(&response);
        });
        format!("http://{addr}/m")
    }

    pub fn http(status: &str, declared: usize, body: &[u8]) -> Vec<u8> {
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
    fn altered_files_are_rejected_and_downloads_can_be_cancelled() {
        let dir = tempfile::tempdir().unwrap();
        let get = |response, sha: &str, stop| {
            ensure_checked(dir.path(), "m.bin", &serve(response), Some(sha), &|_| (), &AtomicBool::new(stop))
        };
        let hello = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
        assert!(format!("{:#}", get(http("200 OK", 5, b"adios"), hello, false).unwrap_err()).contains("no es el esperado"));
        // El servidor no contesta: cancelar no espera a la red.
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let (url, stop) = (format!("http://{}/m", silent.local_addr().unwrap()), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(150));
                stop.store(true, Ordering::SeqCst);
            });
            let error = ensure_checked(dir.path(), "m.bin", &url, None, &|_| (), &stop).unwrap_err();
            assert!(format!("{error:#}").contains("cancelada"));
        });
        assert_eq!(files(dir.path()), 0);
        assert!(get(http("200 OK", 5, b"hello"), hello, false).is_ok());
    }

    #[test]
    fn unwritable_directory_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f");
        std::fs::write(&file, "").unwrap();
        assert!(ensure(&file, "m.bin", "http://x", &|_| ()).is_err());
    }

    #[test]
    fn models_move_without_losing_or_overwriting_anything() {
        let (from, to) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let put = |dir: &tempfile::TempDir, file: &str, text: &str| std::fs::write(dir.path().join(file), text).unwrap();
        put(&from, "ggml-small.bin", "a");
        put(&from, SPEAKER_MODEL_FILE, "igual");
        put(&to, SPEAKER_MODEL_FILE, "igual");
        put(&from, "notas.txt", "de otra persona");
        assert_eq!(downloaded(from.path()), [("ggml-small.bin".into(), 1), (SPEAKER_MODEL_FILE.into(), 5)]);
        move_all(from.path(), to.path(), &|_| ()).unwrap();
        assert!(downloaded(from.path()).is_empty() && from.path().join("notas.txt").exists());
        assert_eq!(downloaded(to.path()).len(), 2);

        put(&from, "ggml-small.bin", "b");
        assert!(move_all(from.path(), to.path(), &|_| ()).unwrap_err().to_string().contains("ggml-small.bin"));
        assert_eq!(std::fs::read(to.path().join("ggml-small.bin")).unwrap(), b"a");
        // Moverse sobre sí misma no borra nada.
        assert!(move_all(to.path(), to.path(), &|_| ()).is_err());
        assert_eq!(downloaded(to.path()).len(), 2);

        // Entre discos se copia; si algo falla, el original se conserva.
        let (source, target) = (from.path().join("ggml-small.bin"), to.path().join("x.bin"));
        assert!(copy_then_remove(&source, &target, 99).unwrap_err().to_string().contains("incompleta"));
        assert!(source.exists() && files(to.path()) == 2);
        copy_then_remove(&source, &target, 1).unwrap();
        assert!(!source.exists() && target.exists());
        put(&from, "ggml-small.bin", "b");
        let error = move_all(from.path(), &to.path().join("no existe"), &|_| ()).unwrap_err();
        assert!(error.to_string().contains("El original sigue"));
    }

    #[test]
    fn known_models_resolve_locally() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(default_whisper_model(dir.path()), "large-v3-turbo");
        for f in ["ggml-small.bin", SPEAKER_MODEL_FILE, OVERLAP_MODEL_FILE] {
            std::fs::write(dir.path().join(f), "x").unwrap();
        }
        assert_eq!(default_whisper_model(dir.path()), "small");
        assert!(ensure_whisper(dir.path(), "small", &|_| ()).unwrap().ends_with("ggml-small.bin"));
        assert!(ensure_speaker_model(dir.path(), &|_| ()).unwrap().ends_with(SPEAKER_MODEL_FILE));
        assert!(ensure_overlap_model(dir.path(), &|_| ()).unwrap().ends_with(OVERLAP_MODEL_FILE));
    }
}
