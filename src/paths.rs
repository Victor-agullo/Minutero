//! Ubicación de modelos, minutas y herramientas externas.
//!
//! La aplicación puede lanzarse desde un acceso directo, desde el PATH o desde
//! el código fuente, así que no se puede depender del directorio de trabajo.

use std::env;
use std::path::{Path, PathBuf};

pub const APP_DIR: &str = "Transcriptor";

/// Entorno del que depende la elección de rutas (separado para poder probarlo).
#[derive(Clone, Debug, Default)]
pub struct Env {
    /// `MINUTERO_HOME`: fuerza el directorio de datos.
    pub override_dir: Option<PathBuf>,
    pub cwd: PathBuf,
    pub exe_dir: PathBuf,
    pub home: PathBuf,
    /// Directorio de datos de aplicaciones del sistema.
    pub app_data: PathBuf,
}

impl Env {
    pub fn current() -> Self {
        let var = |k: &str| env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = var("HOME").or_else(|| var("USERPROFILE")).unwrap_or_default();
        Self {
            override_dir: var("MINUTERO_HOME"),
            cwd: env::current_dir().unwrap_or_default(),
            exe_dir: env::current_exe().ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .unwrap_or_default(),
            app_data: app_data_dir(env::consts::OS, &home, var("LOCALAPPDATA"), var("XDG_DATA_HOME")),
            home,
        }
    }

    /// Directorio que contiene `models/`. Se respeta una carpeta `models/` ya
    /// existente (junto al directorio actual o junto al ejecutable).
    fn base(&self) -> PathBuf {
        if let Some(dir) = &self.override_dir {
            return dir.clone();
        }
        [&self.cwd, &self.exe_dir]
            .into_iter()
            .find(|d| d.join("models").is_dir())
            .unwrap_or(&self.app_data)
            .clone()
    }

    pub fn models_dir(&self) -> PathBuf {
        self.base().join("models")
    }

    pub fn minutes_dir(&self) -> PathBuf {
        if let Some(dir) = &self.override_dir {
            return dir.join("minutas");
        }
        let local = self.cwd.join("minutas");
        if local.is_dir() { local } else { self.home.join("Minutas") }
    }

    /// `ffmpeg` instalado junto a la aplicación o, si no, el del PATH.
    pub fn ffmpeg(&self) -> PathBuf {
        let name = format!("ffmpeg{}", env::consts::EXE_SUFFIX);
        [self.exe_dir.join(&name), self.app_data.join("bin").join(&name)]
            .into_iter()
            .find(|p| p.is_file())
            .unwrap_or_else(|| PathBuf::from("ffmpeg"))
    }
}

fn app_data_dir(os: &str, home: &Path, local: Option<PathBuf>, xdg: Option<PathBuf>) -> PathBuf {
    match os {
        "windows" => local.unwrap_or_else(|| home.join("AppData").join("Local")).join(APP_DIR),
        "macos" => home.join("Library").join("Application Support").join(APP_DIR),
        _ => xdg.unwrap_or_else(|| home.join(".local").join("share")).join("transcriptor"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn data_dir_per_platform() {
        let h = Path::new("/h");
        assert_eq!(app_data_dir("linux", h, None, None), h.join(".local/share/transcriptor"));
        assert_eq!(app_data_dir("linux", h, None, Some("/x".into())), Path::new("/x/transcriptor"));
        assert_eq!(app_data_dir("macos", h, None, None), h.join("Library/Application Support/Transcriptor"));
        assert_eq!(app_data_dir("windows", h, Some("/l".into()), None), Path::new("/l/Transcriptor"));
        assert_eq!(app_data_dir("windows", h, None, None), h.join("AppData/Local/Transcriptor"));
    }

    #[test]
    fn existing_folders_win_over_app_data() {
        let tmp = tempfile::tempdir().unwrap();
        let d = |n: &str| tmp.path().join(n);
        let mut e = Env { override_dir: None, cwd: d("cwd"), exe_dir: d("exe"), home: d("home"), app_data: d("data") };

        assert_eq!(e.models_dir(), d("data").join("models"));
        assert_eq!(e.minutes_dir(), d("home").join("Minutas"));
        assert_eq!(e.ffmpeg(), Path::new("ffmpeg"));

        fs::create_dir_all(d("exe").join("models")).unwrap();
        assert_eq!(e.models_dir(), d("exe").join("models"));
        fs::create_dir_all(d("cwd").join("models")).unwrap();
        fs::create_dir_all(d("cwd").join("minutas")).unwrap();
        assert_eq!(e.models_dir(), d("cwd").join("models"));
        assert_eq!(e.minutes_dir(), d("cwd").join("minutas"));

        let ff = d("exe").join(format!("ffmpeg{}", env::consts::EXE_SUFFIX));
        fs::write(&ff, "").unwrap();
        assert_eq!(e.ffmpeg(), ff);

        e.override_dir = Some(d("forced"));
        assert_eq!(e.models_dir(), d("forced").join("models"));
        assert_eq!(e.minutes_dir(), d("forced").join("minutas"));
    }

    #[test]
    fn current_environment_is_usable() {
        let e = Env::current();
        assert!(e.exe_dir.is_dir());
        assert!(!e.app_data.as_os_str().is_empty());
    }
}
