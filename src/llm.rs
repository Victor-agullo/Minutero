//! Modelo de lenguaje local para los resúmenes.
//!
//! Se ejecuta con `llama-server` (proyecto llama.cpp) como proceso aparte: al
//! terminar, el sistema recupera toda su memoria, y un fallo no afecta a la
//! transcripción. Escucha solo en este equipo, en un puerto aleatorio y con una
//! clave de un solo uso. El motor y los modelos son versiones fijas, verificadas
//! con SHA-256.

use anyhow::{Context, Result, anyhow, bail};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::runtime::Runtime;

use crate::models::ensure_checked;

pub struct LlmModel {
    pub id: &'static str,
    pub label: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    /// Espacio en disco (GB), incluido el motor.
    pub disk_gb: f32,
    /// Memoria máxima medida con [`CONTEXT`] (GB).
    pub ram_gb: f32,
}

pub const MODELS: [LlmModel; 2] = [
    LlmModel {
        id: "qwen3.5-4b",
        label: "Qwen 3.5 4B (recomendado)",
        url: "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf",
        sha256: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        disk_gb: 2.9,
        ram_gb: 3.5,
    },
    LlmModel {
        id: "qwen3.5-2b",
        label: "Qwen 3.5 2B (ligero, menos fiable)",
        url: "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf",
        sha256: "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
        disk_gb: 1.4,
        ram_gb: 1.7,
    },
];

/// Contexto (tokens). Más contexto es más memoria; las reuniones largas se resumen por partes.
pub const CONTEXT: u32 = 8192;
const MAX_ANSWER: u32 = 1400;
const START_TIMEOUT: Duration = Duration::from_secs(180);

const ENGINE_VERSION: &str = "b13710";
const ENGINE_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download";

/// Paquete del motor para cada sistema: (sistema, arquitectura, archivo, SHA-256).
const ENGINES: [(&str, &str, &str, &str); 4] = [
    ("linux", "x86_64", "ubuntu-vulkan-x64.tar.gz", "1dd42dd0b69bb98b264485ddcdd2b4c800de9323a975dc24252cf1055b9cc411"),
    ("linux", "aarch64", "ubuntu-vulkan-arm64.tar.gz", "6c99834a00d0ca2bf217992c86af3957ebe7aa94ec4bd959dcccf6269259870f"),
    ("windows", "x86_64", "win-vulkan-x64.zip", "0fc304dd213c509effb10065311497023d1e708f69e0a7aee3a666812d4fd0e4"),
    ("macos", "aarch64", "macos-arm64.tar.gz", "b7230e12bf630c17c6a152aed77c5c9f9e2e154203013c0e54d5c1be7febb55d"),
];

pub fn model(id: &str) -> &'static LlmModel {
    MODELS.iter().find(|m| m.id == id).unwrap_or(&MODELS[0])
}

pub fn model_file(m: &LlmModel) -> String {
    format!("{}.gguf", m.id)
}

fn engine_dir(data: &Path) -> PathBuf {
    data.join("llm").join(ENGINE_VERSION)
}

pub fn is_downloaded(data: &Path, models: &Path, m: &LlmModel) -> bool {
    models.join(model_file(m)).is_file() && engine_dir(data).is_dir()
}

fn engine_package(os: &str, arch: &str) -> Result<(&'static str, &'static str)> {
    ENGINES.iter().find(|e| e.0 == os && e.1 == arch).map(|e| (e.2, e.3))
        .ok_or_else(|| anyhow!("Los resúmenes no están disponibles para {os} {arch}"))
}

/// Hay motor de resúmenes para este sistema (no lo hay para Mac con procesador Intel).
pub fn is_supported() -> bool {
    engine_package(std::env::consts::OS, std::env::consts::ARCH).is_ok()
}

/// Archivos necesarios, ya en el disco.
#[derive(Clone, Debug)]
pub struct Files {
    pub server: PathBuf,
    pub model: PathBuf,
}

/// Descarga lo que falte: el motor en `data` y el modelo en `models`.
pub fn ensure(
    data: &Path, models: &Path, m: &LlmModel, status: &dyn Fn(String), stop: &AtomicBool,
) -> Result<Files> {
    let (package, sha256) = engine_package(std::env::consts::OS, std::env::consts::ARCH)?;
    let url = format!("{ENGINE_URL}/{ENGINE_VERSION}/llama-{ENGINE_VERSION}-bin-{package}");
    let server = ensure_engine(&engine_dir(data), package, &url, sha256, status, stop)?;
    let model = ensure_checked(models, &model_file(m), m.url, Some(m.sha256), status, stop)?;
    Ok(Files { server, model })
}

fn ensure_engine(
    dir: &Path, package: &str, url: &str, sha256: &str, status: &dyn Fn(String), stop: &AtomicBool,
) -> Result<PathBuf> {
    if !dir.is_dir() {
        let parent = dir.parent().context("carpeta del motor no válida")?;
        let archive = ensure_checked(parent, package, url, Some(sha256), status, stop)?;
        // Se extrae aparte y se renombra al final: nunca queda un motor a medias.
        let temp = dir.with_extension(format!("{}.tmp", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp);
        std::fs::create_dir_all(&temp)?;
        // `tar` viene con Linux, macOS y Windows 10/11 (donde también abre .zip).
        let mut tar = Command::new(if cfg!(windows) { r"C:\Windows\System32\tar.exe" } else { "tar" });
        let extracted = hidden(&mut tar).arg("-xf").arg(&archive).arg("-C").arg(&temp).stdin(Stdio::null()).status();
        let _ = std::fs::remove_file(&archive);
        if !extracted.context("No se pudo ejecutar tar")?.success() {
            let _ = std::fs::remove_dir_all(&temp);
            bail!("No se pudo descomprimir {package}");
        }
        std::fs::rename(&temp, dir)?;
    }
    let name = format!("llama-server{}", std::env::consts::EXE_SUFFIX);
    // Según el sistema, el paquete lleva o no una carpeta dentro.
    std::fs::read_dir(dir)?.flatten().map(|e| e.path().join(&name)).chain([dir.join(&name)])
        .find(|p| p.is_file())
        .with_context(|| format!("El motor de resúmenes está incompleto. Borra la carpeta {}", dir.display()))
}

/// Evita que Windows abra una consola.
fn hidden(command: &mut Command) -> &mut Command {
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(command, 0x0800_0000); // CREATE_NO_WINDOW
    command
}

/// Si el programa se cierra de golpe, el modelo no debe quedarse ocupando memoria.
#[cfg(target_os = "linux")]
fn die_with_parent() -> std::io::Result<()> {
    // SAFETY: `prctl` con estos argumentos no accede a memoria.
    unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) };
    Ok(())
}

/// Genera texto a partir de instrucciones y un contenido.
pub trait Generator {
    /// `cancelled` se consulta varias veces por segundo mientras se espera.
    fn generate(&mut self, instructions: &str, content: &str, cancelled: &dyn Fn() -> bool) -> Result<String>;
}

/// `llama-server` en marcha. Al soltarlo se cierra y libera su memoria.
pub struct Server {
    child: Child,
    url: String,
    key: String,
    http: reqwest::Client,
    runtime: Runtime,
}

impl Server {
    /// `cpu_only`: sin gráfica y con prioridad baja, para no estorbar a Whisper.
    pub fn start(files: &Files, cpu_only: bool, cancelled: &dyn Fn() -> bool) -> Result<Self> {
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let mut secret = [0u8; 16];
        getrandom::fill(&mut secret).map_err(|e| anyhow!("Sin números aleatorios seguros: {e}"))?;
        let key: String = secret.iter().map(|b| format!("{b:02x}")).collect();
        let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).max(1);

        let mut command = Command::new(&files.server);
        command.arg("-m").arg(&files.model)
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "-c", &CONTEXT.to_string()])
            .args(["-t", &threads.to_string(), "-np", "1", "-cram", "0"])
            // Sin proyectar el archivo en memoria: ocupa un 30 % menos (medido).
            .args(["-lm", "none", "--reasoning", "off", "--no-ui", "--offline", "--log-disable"])
            // Por el entorno: los argumentos son visibles para el resto de usuarios.
            .env("LLAMA_API_KEY", &key)
            .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        if cpu_only {
            command.args(["--device", "none", "--prio", "-1"]);
        }
        #[cfg(target_os = "linux")]
        // SAFETY: `die_with_parent` solo hace una llamada al sistema, válida entre `fork` y `exec`.
        unsafe {
            std::os::unix::process::CommandExt::pre_exec(&mut command, die_with_parent);
        }
        let child = hidden(&mut command).spawn().context("No se pudo iniciar el modelo de resúmenes")?;
        let mut server = Self {
            child,
            url: format!("http://127.0.0.1:{port}"),
            key,
            http: reqwest::Client::builder().no_proxy().build()?,
            runtime: Runtime::new()?,
        };
        server.wait_ready(cancelled)?;
        Ok(server)
    }

    fn wait_ready(&mut self, cancelled: &dyn Fn() -> bool) -> Result<()> {
        let limit = Instant::now() + START_TIMEOUT;
        loop {
            if let Some(code) = self.child.try_wait()? {
                bail!("El modelo de resúmenes no arranca ({code}). Puede faltar memoria o alguna biblioteca del sistema");
            }
            if cancelled() || Instant::now() > limit {
                bail!("Carga del modelo de resúmenes interrumpida");
            }
            let request = self.http.get(format!("{}/health", self.url)).timeout(Duration::from_secs(1));
            // El límite de tiempo necesita crearse dentro del entorno asíncrono.
            if self.runtime.block_on(async { request.send().await }).is_ok_and(|r| r.status().is_success()) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Generator for Server {
    fn generate(&mut self, instructions: &str, content: &str, cancelled: &dyn Fn() -> bool) -> Result<String> {
        let body = serde_json::json!({
            "messages": [
                { "role": "system", "content": instructions },
                { "role": "user", "content": content },
            ],
            "temperature": 0.2,
            "max_tokens": MAX_ANSWER,
        });
        let request = self.http.post(format!("{}/v1/chat/completions", self.url))
            .bearer_auth(&self.key)
            .header("Content-Type", "application/json")
            .body(body.to_string());
        let answer = async {
            let response = request.send().await.context("El modelo de resúmenes se ha cerrado")?;
            let status = response.status();
            let bytes = response.bytes().await?;
            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
            if !status.is_success() {
                bail!("El modelo de resúmenes ha fallado ({status}): {}", json["error"]["message"]);
            }
            let text = json["choices"][0]["message"]["content"].as_str().unwrap_or_default().trim().to_string();
            if text.is_empty() {
                bail!("El modelo de resúmenes no ha devuelto texto");
            }
            Ok(text)
        };
        let interrupted = async {
            while !cancelled() {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        self.runtime.block_on(async {
            tokio::select! {
                result = answer => result,
                () = interrupted => bail!("Resumen interrumpido"),
            }
        })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Señal de parada compartida, consultada como función.
pub fn stopped(stop: &AtomicBool) -> bool {
    stop.load(Ordering::SeqCst)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::models::tests::{http, serve};

    #[test]
    fn known_systems_and_models() {
        for (os, arch, ..) in ENGINES {
            assert!(engine_package(os, arch).is_ok());
        }
        assert!(engine_package("macos", "x86_64").unwrap_err().to_string().contains("no están disponibles"));
        assert_eq!(model("no existe").id, MODELS[0].id);
        assert_eq!(model(MODELS[1].id).id, MODELS[1].id);
    }

    #[test]
    #[cfg(unix)]
    fn engine_is_downloaded_verified_and_unpacked() {
        let name = "llama-server";
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir(tmp.path().join("llama-x")).unwrap();
        std::fs::write(tmp.path().join("llama-x").join(name), "binario").unwrap();
        let packed = Command::new("tar").arg("-czf").arg(tmp.path().join("a.tgz")).arg("-C").arg(tmp.path())
            .arg("llama-x").status().unwrap();
        assert!(packed.success());
        let bytes = std::fs::read(tmp.path().join("a.tgz")).unwrap();
        let sha = |b: &[u8]| -> String {
            use sha2::Digest;
            sha2::Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect()
        };
        let dir = tmp.path().join("llm/v1");
        let get = |body: &[u8]| {
            let url = serve(http("200 OK", body.len(), body));
            ensure_engine(&dir, "a.tgz", &url, &sha(body), &|_| (), &AtomicBool::new(false))
        };
        assert!(get(b"no es un paquete").unwrap_err().to_string().contains("descomprimir"));
        assert!(!dir.exists());
        let server = get(&bytes).unwrap();
        assert_eq!(std::fs::read_to_string(&server).unwrap(), "binario");
        assert_eq!(std::fs::read_dir(tmp.path().join("llm")).unwrap().count(), 1, "deben borrarse los temporales");
        std::fs::remove_file(server).unwrap();
        assert!(get(&bytes).unwrap_err().to_string().contains("incompleto"));
    }

    /// Imita a `llama-server`: contesta según el contenido y exige la clave.
    #[cfg(target_os = "linux")]
    pub const FAKE_SERVER: &str = r####"#!/usr/bin/env python3
import http.server, json, os, sys, time
if "roto" in sys.argv[2]: sys.exit(3)
if "lento" in sys.argv[2]: time.sleep(60)
ready = time.time() + 0.3
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, text):
        self.send_response(code); self.end_headers(); self.wfile.write(text.encode())
    def do_GET(self): self.reply(200 if time.time() > ready else 503, "{}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        said = body["messages"][1]["content"]
        if self.headers["Authorization"] != "Bearer " + os.environ["LLAMA_API_KEY"]: return self.reply(401, "{}")
        if "tarda" in said: time.sleep(60)
        if "falla" in said: return self.reply(500, '{"error":{"message":"sin memoria"}}')
        text = "" if "nada" in said else "### Resumen\nSpeaker 1 saluda. " + " ".join(sys.argv[-4:])
        self.reply(200, json.dumps({"choices": [{"message": {"content": text}}]}))
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
"####;

    /// Instala el motor simulado y un modelo vacío en `data`.
    #[cfg(target_os = "linux")]
    pub fn install_fake(data: &Path) {
        use std::os::unix::fs::PermissionsExt;
        let dir = engine_dir(data);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(data.join("models")).unwrap();
        let server = dir.join("llama-server");
        std::fs::write(&server, FAKE_SERVER).unwrap();
        std::fs::set_permissions(&server, std::fs::Permissions::from_mode(0o755)).unwrap();
        for m in &MODELS {
            std::fs::write(data.join("models").join(model_file(m)), "").unwrap();
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn server_answers_fails_and_stops() {
        let data = tempfile::tempdir().unwrap();
        let models = data.path().join("models");
        assert!(!is_downloaded(data.path(), &models, &MODELS[0]));
        install_fake(data.path());
        assert!(is_downloaded(data.path(), &models, &MODELS[0]) && is_supported());
        let files = ensure(data.path(), &models, &MODELS[0], &|_| (), &AtomicBool::new(false)).unwrap();

        // El sistema cerrará el modelo si el programa muere (aquí se comprueba y se deshace).
        die_with_parent().unwrap();
        let mut signal = 0;
        // SAFETY: `signal` es válido durante las dos llamadas.
        unsafe {
            libc::prctl(libc::PR_GET_PDEATHSIG, &mut signal);
            libc::prctl(libc::PR_SET_PDEATHSIG, 0);
        }
        assert_eq!(signal, libc::SIGKILL);

        let never = || false;
        let mut server = Server::start(&files, true, &never).unwrap();
        let answer = server.generate("resume", "hola", &never).unwrap();
        assert!(answer.contains("--device none --prio -1"), "en paralelo no debe usar la gráfica: {answer}");
        assert!(server.generate("", "falla", &never).unwrap_err().to_string().contains("sin memoria"));
        assert!(server.generate("", "nada", &never).unwrap_err().to_string().contains("no ha devuelto"));
        let limit = Instant::now() + Duration::from_millis(300);
        assert!(server.generate("", "tarda", &|| Instant::now() > limit).unwrap_err().to_string().contains("interrumpido"));
        let pid = server.child.id();
        drop(server);
        assert!(!Path::new(&format!("/proc/{pid}")).exists());

        let broken = Files { model: "roto".into(), ..files.clone() };
        assert!(Server::start(&broken, false, &never).err().unwrap().to_string().contains("no arranca"));
        let slow = Files { model: "lento".into(), ..files.clone() };
        assert!(Server::start(&slow, false, &|| true).err().unwrap().to_string().contains("interrumpida"));
        let missing = Files { server: "/no/existe".into(), ..files };
        assert!(Server::start(&missing, false, &never).is_err());
    }
}
