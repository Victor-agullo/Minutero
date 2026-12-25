//! Recuerdo de voces entre sesiones (opcional, desactivado por defecto).
//!
//! Una huella de voz es un dato biométrico, así que:
//! * Cada huella se cifra (XChaCha20-Poly1305) con una clave propia y aleatoria.
//!   El nombre también va cifrado.
//! * Las claves no están en el disco junto a las huellas, sino en el almacén de
//!   credenciales del sistema (Secret Service, Administrador de credenciales o
//!   Llavero). Si no hay almacén, no se guarda nada: nunca se escribe sin cifrar.
//! * Para leerlas, el sistema pide la contraseña del usuario. El programa nunca la ve.
//! * Borrar una huella destruye su clave: una copia antigua del archivo (copias de
//!   seguridad, sectores del disco) queda ilegible. Borrar no exige contraseña.
//! * La fecha de la última escucha está autenticada: si alguien la cambia para
//!   alargar la vida de una huella, deja de poder descifrarse.

use anyhow::{Context, Result, anyhow, bail};
use chacha20poly1305::aead::{Aead, KeyInit, Payload};
use chacha20poly1305::{XChaCha20Poly1305, XNonce};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

pub const FILE: &str = "voces.cifrado";
const DAY: i64 = 24 * 3600;
const KEY: usize = 32;
const ID: usize = 8;
/// El almacén de Windows admite 2560 bytes por credencial.
const MAX_VOICES: usize = 60;
/// Los datos se rellenan a un múltiplo de este tamaño para no revelar la longitud del nombre.
const PADDING: usize = 4096;

// ── Clave y contraseña del sistema ────────────────────────────────────────

/// Dónde se guardan las claves.
pub trait KeyStore: Send + Sync {
    fn load(&self) -> Result<Zeroizing<Vec<u8>>>;
    /// Sin claves se elimina la entrada.
    fn save(&self, keys: &[u8]) -> Result<()>;
}

/// Almacén de credenciales del sistema operativo.
pub struct SystemKeyStore {
    entry: fn() -> Result<keyring::Entry>,
}

impl Default for SystemKeyStore {
    fn default() -> Self {
        Self { entry: system_entry }
    }
}

fn system_entry() -> Result<keyring::Entry> {
    keyring::Entry::new("Transcriptor", "huellas-de-voz")
        .context("No hay un almacén de credenciales disponible (en Linux: GNOME Keyring o KWallet)")
}

impl KeyStore for SystemKeyStore {
    fn load(&self) -> Result<Zeroizing<Vec<u8>>> {
        match (self.entry)()?.get_secret() {
            Ok(keys) => Ok(Zeroizing::new(keys)),
            Err(keyring::Error::NoEntry) => Ok(Zeroizing::default()),
            Err(e) => Err(anyhow!("No se pudo leer el almacén de credenciales: {e}")),
        }
    }

    fn save(&self, keys: &[u8]) -> Result<()> {
        let entry = (self.entry)()?;
        let result = if keys.is_empty() { entry.delete_credential() } else { entry.set_secret(keys) };
        match result {
            Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
            Err(e) => Err(anyhow!("No se pudo escribir en el almacén de credenciales: {e}")),
        }
    }
}

/// Acción de polkit (Linux) que exige la contraseña de quien usa el equipo.
pub const POLKIT_ACTION: &str = "io.github.victor-agullo.transcriptor.voiceprints";
pub const POLKIT_POLICY: &str = include_str!("../packaging/io.github.victor-agullo.transcriptor.policy");

/// Pide la contraseña del sistema con el diálogo del propio sistema y espera la respuesta.
pub fn system_password() -> Result<()> {
    use robius_authentication::{AndroidText, Context, Error, PolicyBuilder, Text, WindowsText};
    let text = Text {
        android: AndroidText { title: "", subtitle: None, description: None },
        apple: "acceder a las huellas de voz guardadas",
        windows: WindowsText::new("Transcriptor", "Acceder a las huellas de voz guardadas")
            .context("texto demasiado largo")?,
    };
    let policy = PolicyBuilder::new().action_ids([POLKIT_ACTION]).password(true).build()
        .context("política de autenticación no válida")?;
    let (tx, rx) = std::sync::mpsc::channel();
    Context::new(())
        .authenticate(text, &policy, move |result| {
            let _ = tx.send(result);
        })
        .and_then(|()| rx.recv().unwrap_or(Err(Error::Unknown)))
        .map_err(|e| anyhow!(explain(&e)))
}

#[cfg(target_os = "linux")]
const PASSWORD_HINT: &str = " Vuelve a ejecutar el instalador o registra el permiso con:\n\
    transcriptor --polkit-policy | sudo tee /usr/share/polkit-1/actions/io.github.victor-agullo.transcriptor.policy";
#[cfg(not(target_os = "linux"))]
const PASSWORD_HINT: &str = "";

fn explain(error: &robius_authentication::Error) -> String {
    use robius_authentication::Error;
    match error {
        Error::UserCanceled => "Has cancelado la petición de contraseña".into(),
        Error::Authentication => "La contraseña no es correcta".into(),
        e => format!("El sistema no ha podido pedir la contraseña ({e:?}).{PASSWORD_HINT}"),
    }
}

// ── Archivo ───────────────────────────────────────────────────────────────

#[derive(Default, Serialize, Deserialize)]
struct Book {
    records: Vec<Record>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Record {
    id: [u8; ID],
    /// Última vez que se oyó la voz (segundos Unix). Sin cifrar, para poder
    /// caducar sin contraseña, pero autenticada.
    last_heard: i64,
    nonce: [u8; 24],
    data: Vec<u8>,
}

impl Record {
    fn authenticated(&self) -> Vec<u8> {
        [&self.id[..], &self.last_heard.to_le_bytes()].concat()
    }

    fn expired(&self, now: i64, days: u8) -> bool {
        // Una fecha futura indica que se ha manipulado el reloj: no alarga la vida.
        now - self.last_heard >= days as i64 * DAY || self.last_heard - now > DAY
    }
}

/// Huella descifrada. Se borra de la memoria al soltarla.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Zeroize, ZeroizeOnDrop)]
pub struct Voice {
    pub name: String,
    pub embedding: Vec<f32>,
    #[serde(skip)]
    pub last_heard: i64,
}

impl Voice {
    pub fn days_left(&self, now: i64, days: u8) -> i64 {
        ((self.last_heard + days as i64 * DAY - now) as f64 / DAY as f64).ceil().max(0.0) as i64
    }
}

pub fn unix_now() -> i64 {
    chrono::Utc::now().timestamp()
}

fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|e| anyhow!("Sin números aleatorios seguros: {e}"))?;
    Ok(bytes)
}

pub fn same_name(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

/// Huellas guardadas en este equipo.
pub struct VoiceBook {
    path: PathBuf,
    keys: Box<dyn KeyStore>,
    now: fn() -> i64,
    busy: Mutex<()>,
}

/// Huellas guardadas en `dir`, con las claves en el almacén del sistema.
pub fn system_book(dir: &Path) -> VoiceBook {
    VoiceBook::new(dir, Box::new(SystemKeyStore::default()), unix_now)
}

impl VoiceBook {
    pub fn new(dir: &Path, keys: Box<dyn KeyStore>, now: fn() -> i64) -> Self {
        Self { path: dir.join(FILE), keys, now, busy: Mutex::new(()) }
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        self.busy.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn read(&self) -> Result<Book> {
        match std::fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice(&bytes).context("El archivo de huellas de voz está dañado"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Book::default()),
            Err(e) => Err(e).context("No se pudo leer el archivo de huellas de voz"),
        }
    }

    fn write(&self, book: &Book) -> Result<()> {
        if book.records.is_empty() {
            return self.remove_file();
        }
        crate::paths::write_private(&self.path, &serde_json::to_vec(book)?)
    }

    fn remove_file(&self) -> Result<()> {
        match std::fs::remove_file(&self.path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                Err(e).context("No se pudo borrar el archivo de huellas de voz")
            }
            _ => Ok(()),
        }
    }

    /// Conserva solo las claves de las huellas que siguen en el archivo.
    fn keep_keys(&self, book: &Book) -> Result<()> {
        let keys = self.keys.load()?;
        let mut kept = Zeroizing::new(Vec::with_capacity(keys.len()));
        for entry in keys.chunks_exact(ID + KEY).filter(|k| book.records.iter().any(|r| r.id == k[..ID])) {
            kept.extend_from_slice(entry);
        }
        if kept.len() != keys.len() {
            self.keys.save(&kept)?;
        }
        Ok(())
    }

    /// Nº de huellas guardadas (no necesita contraseña).
    pub fn count(&self) -> usize {
        self.read().map_or(0, |b| b.records.len())
    }

    /// Borra las huellas caducadas y sus claves. No necesita contraseña.
    pub fn purge_expired(&self, days: u8) -> Result<usize> {
        let _guard = self.lock();
        let mut book = self.read()?;
        let (before, now) = (book.records.len(), (self.now)());
        book.records.retain(|r| !r.expired(now, days));
        let removed = before - book.records.len();
        if removed > 0 {
            self.write(&book)?;
            self.keep_keys(&book)?;
        }
        Ok(removed)
    }

    /// Descifra las huellas vigentes tras comprobar la contraseña del sistema.
    pub fn unlock(&self, authenticate: fn() -> Result<()>, days: u8) -> Result<Vec<Voice>> {
        authenticate()?;
        self.purge_expired(days)?;
        self.open_all()
    }

    /// Descifra las huellas. Solo para quien ya ha comprobado la contraseña.
    pub fn open_all(&self) -> Result<Vec<Voice>> {
        let _guard = self.lock();
        let mut book = self.read()?;
        let keys = self.keys.load()?;
        let mut voices = Vec::new();
        // Lo que no se puede descifrar (manipulado o sin clave) no sirve: se elimina.
        book.records.retain(|r| {
            let voice = open(r, &keys);
            let ok = voice.is_some();
            voices.extend(voice);
            ok
        });
        self.write(&book)?;
        self.keep_keys(&book)?;
        Ok(voices)
    }

    /// Guarda o sustituye una huella. Siempre con identificador y clave nuevos, de
    /// modo que las versiones anteriores del archivo quedan ilegibles.
    pub fn store(&self, voice: &Voice) -> Result<()> {
        let _guard = self.lock();
        let mut book = self.read()?;
        let mut keys = self.keys.load()?;
        let replaced = self.locate(&book, &keys, &voice.name);
        book.records.retain(|r| Some(r.id) != replaced);
        if book.records.len() >= MAX_VOICES {
            bail!("Ya hay {MAX_VOICES} huellas de voz guardadas: borra alguna para añadir otra");
        }

        let (id, key) = (random::<ID>()?, Zeroizing::new(random::<KEY>()?));
        let record = seal(voice, id, &key)?;
        book.records.push(record);
        keys.extend_from_slice(&id);
        keys.extend_from_slice(&key[..]);
        // Primero la clave: si falla el almacén, no queda nada a medias en el disco.
        self.keys.save(&keys)?;
        self.write(&book)?;
        self.keep_keys(&book)
    }

    /// Elimina la huella con ese nombre. Hay que haber desbloqueado antes: los
    /// nombres están cifrados.
    pub fn forget(&self, name: &str) -> Result<()> {
        let _guard = self.lock();
        let mut book = self.read()?;
        let id = self.locate(&book, &self.keys.load()?, name)
            .ok_or_else(|| anyhow!("No hay ninguna huella de voz con el nombre «{}»", name.trim()))?;
        book.records.retain(|r| r.id != id);
        self.write(&book)?;
        self.keep_keys(&book)
    }

    /// Elimina todas las huellas y todas las claves. No necesita contraseña.
    pub fn forget_all(&self) -> Result<()> {
        let _guard = self.lock();
        // Se intentan ambas cosas aunque falle una: cualquiera de las dos basta
        // para que las huellas dejen de ser legibles.
        let (file, keys) = (self.remove_file(), self.keys.save(&[]));
        file.and(keys)
    }

    fn locate(&self, book: &Book, keys: &[u8], name: &str) -> Option<[u8; ID]> {
        book.records.iter().find(|r| open(r, keys).is_some_and(|v| same_name(&v.name, name))).map(|r| r.id)
    }
}

fn seal(voice: &Voice, id: [u8; ID], key: &[u8; KEY]) -> Result<Record> {
    let mut plain = Zeroizing::new(Vec::with_capacity(4 * PADDING));
    serde_json::to_writer(&mut *plain, voice)?;
    let padded = plain.len().next_multiple_of(PADDING);
    plain.resize(padded, b' ');
    let mut record = Record { id, last_heard: voice.last_heard, nonce: random()?, data: vec![] };
    record.data = XChaCha20Poly1305::new(key.into())
        .encrypt(&XNonce::from(record.nonce), Payload { msg: &plain, aad: &record.authenticated() })
        .map_err(|_| anyhow!("No se pudo cifrar la huella de voz"))?;
    Ok(record)
}

fn open(record: &Record, keys: &[u8]) -> Option<Voice> {
    let entry = keys.chunks_exact(ID + KEY).find(|k| k[..ID] == record.id)?;
    let plain = XChaCha20Poly1305::new_from_slice(&entry[ID..]).ok()?
        .decrypt(&XNonce::from(record.nonce), Payload { msg: &record.data, aad: &record.authenticated() })
        .ok()?;
    let mut voice: Voice = serde_json::from_slice(&Zeroizing::new(plain)).ok()?;
    voice.last_heard = record.last_heard;
    Some(voice)
}

pub fn find<'a>(voices: &'a [Voice], name: &str) -> Option<&'a Voice> {
    voices.iter().find(|v| same_name(&v.name, name))
}

// ── Reconocimiento ────────────────────────────────────────────────────────

/// Parecido mínimo entre la voz de un hablante y una huella guardada.
pub const MATCH_THRESHOLD: f32 = 0.55;

fn similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0; // huella de otro modelo de voces
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Empareja hablantes con huellas, de más a menos parecido y sin repetir.
/// Devuelve `(posición en speakers, posición en voices)`.
pub fn recognize(speakers: &[&[f32]], voices: &[Voice]) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize, f32)> = speakers.iter().enumerate()
        .flat_map(|(s, e)| voices.iter().enumerate().map(move |(v, voice)| (s, v, similarity(e, &voice.embedding))))
        .filter(|p| p.2 >= MATCH_THRESHOLD)
        .collect();
    pairs.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (s, v, _) in pairs {
        if !out.iter().any(|&(os, ov)| os == s || ov == v) {
            out.push((s, v));
        }
    }
    out
}

/// Mezcla la huella guardada con lo oído ahora: sigue los cambios de micrófono o de voz.
pub fn blend(old: &[f32], new: &[f32]) -> Vec<f32> {
    if old.len() != new.len() {
        return new.to_vec();
    }
    let sum: Vec<f32> = old.iter().zip(new).map(|(a, b)| a + b).collect();
    let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    sum.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    /// Almacén de claves en memoria, con acceso desde la prueba.
    #[derive(Clone, Default)]
    pub struct FakeKeys(pub Arc<Mutex<Option<Vec<u8>>>>);
    impl FakeKeys {
        pub fn new() -> Self {
            Self(Arc::new(Mutex::new(Some(vec![]))))
        }
        fn bytes(&self) -> Vec<u8> {
            self.0.lock().unwrap().clone().unwrap_or_default()
        }
    }
    impl KeyStore for FakeKeys {
        fn load(&self) -> Result<Zeroizing<Vec<u8>>> {
            self.0.lock().unwrap().clone().map(Zeroizing::new).context("almacén bloqueado")
        }
        fn save(&self, keys: &[u8]) -> Result<()> {
            *self.0.lock().unwrap().as_mut().context("almacén bloqueado")? = keys.to_vec();
            Ok(())
        }
    }

    pub fn person(name: &str, who: usize, last_heard: i64) -> Voice {
        Voice { name: name.into(), embedding: crate::diarize::tests::voice(who, 0), last_heard }
    }

    const START: i64 = 1_800_000_000;

    fn names(voices: &[Voice]) -> Vec<&str> {
        voices.iter().map(|v| v.name.as_str()).collect()
    }

    #[test]
    fn stored_encrypted_and_read_only_with_the_password() {
        let dir = tempfile::tempdir().unwrap();
        let keys = FakeKeys::new();
        let book = VoiceBook::new(dir.path(), Box::new(keys.clone()), || START);
        book.store(&person("Ana", 0, START)).unwrap();
        book.store(&person("Un nombre bastante más largo", 1, START)).unwrap();

        let file = std::fs::read(dir.path().join(FILE)).unwrap();
        assert!(!String::from_utf8_lossy(&file).contains("Ana"));
        let raw: Book = serde_json::from_slice(&file).unwrap();
        assert_eq!(raw.records[0].data.len(), raw.records[1].data.len(), "el tamaño delata el nombre");
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(dir.path().join(FILE)).unwrap().permissions().mode() & 0o77, 0);
        }

        assert!(book.unlock(|| bail!("contraseña incorrecta"), 7).is_err());
        let voices = book.unlock(|| Ok(()), 7).unwrap();
        assert_eq!(voices[0], person("Ana", 0, START));
        assert_eq!((voices.len(), book.count()), (2, 2));
        assert_eq!((voices[0].days_left(START, 7), voices[0].days_left(START + 6 * DAY + 5, 7)), (7, 1));
        assert_eq!(voices[0].days_left(START + 9 * DAY, 7), 0);
    }

    #[test]
    fn replacing_or_deleting_destroys_the_old_key() {
        let dir = tempfile::tempdir().unwrap();
        let keys = FakeKeys::new();
        let book = VoiceBook::new(dir.path(), Box::new(keys.clone()), || START);
        book.store(&person("Ana", 0, START)).unwrap();
        book.store(&person("Luis", 1, START)).unwrap();
        let backup = std::fs::read(dir.path().join(FILE)).unwrap();

        book.store(&person(" ana ", 2, START)).unwrap();
        assert_eq!((book.count(), keys.bytes().len()), (2, 2 * (ID + KEY)));
        book.forget("LUIS").unwrap();
        assert_eq!(keys.bytes().len(), ID + KEY);
        assert!(book.forget("Luis").unwrap_err().to_string().contains("«Luis»"));

        // Una copia de seguridad anterior ya no se puede leer, y se descarta.
        std::fs::write(dir.path().join(FILE), backup).unwrap();
        assert!(book.open_all().unwrap().is_empty());
        assert!(!dir.path().join(FILE).exists() && keys.bytes().is_empty());

        book.store(&person("Ana", 0, START)).unwrap();
        book.forget_all().unwrap();
        assert!(!dir.path().join(FILE).exists() && keys.bytes().is_empty());
        book.forget_all().unwrap(); // sin nada que borrar
    }

    #[test]
    fn unheard_voices_expire_and_dates_cannot_be_forged() {
        static NOW: AtomicI64 = AtomicI64::new(START);
        let dir = tempfile::tempdir().unwrap();
        let keys = FakeKeys::new();
        let book = VoiceBook::new(dir.path(), Box::new(keys.clone()), || NOW.load(Ordering::SeqCst));
        book.store(&person("Ana", 0, START)).unwrap();
        book.store(&person("Luis", 1, START + 2 * DAY)).unwrap();

        NOW.store(START + 7 * DAY - 1, Ordering::SeqCst);
        assert_eq!(book.purge_expired(7).unwrap(), 0);
        NOW.store(START + 7 * DAY, Ordering::SeqCst);
        assert_eq!(names(&book.unlock(|| Ok(()), 7).unwrap()), ["Luis"]);
        assert_eq!(keys.bytes().len(), ID + KEY);

        // Cambiar la fecha en el archivo para que dure más la hace ilegible.
        let mut raw: Book = serde_json::from_slice(&std::fs::read(dir.path().join(FILE)).unwrap()).unwrap();
        raw.records[0].last_heard += DAY;
        std::fs::write(dir.path().join(FILE), serde_json::to_vec(&raw).unwrap()).unwrap();
        assert!(book.unlock(|| Ok(()), 7).unwrap().is_empty());

        // Atrasar el reloj tampoco la alarga.
        book.store(&person("Ana", 0, START + 7 * DAY)).unwrap();
        NOW.store(START, Ordering::SeqCst);
        assert_eq!(book.purge_expired(7).unwrap(), 1);
    }

    #[test]
    fn nothing_is_written_without_a_key_store() {
        let dir = tempfile::tempdir().unwrap();
        let keys = FakeKeys::default(); // bloqueado
        let book = VoiceBook::new(dir.path(), Box::new(keys.clone()), || START);
        assert!(book.store(&person("Ana", 0, START)).is_err());
        assert!(!dir.path().join(FILE).exists());

        // Borrar todo elimina el archivo aunque el almacén falle, y avisa.
        std::fs::write(dir.path().join(FILE), "roto").unwrap();
        assert!(book.open_all().unwrap_err().to_string().contains("dañado"));
        assert!(book.forget_all().is_err());
        assert!(!dir.path().join(FILE).exists());

        std::fs::create_dir(dir.path().join(FILE)).unwrap();
        assert!(book.open_all().is_err() && book.forget_all().is_err());
    }

    #[test]
    fn there_is_a_limit() {
        let dir = tempfile::tempdir().unwrap();
        let book = VoiceBook::new(dir.path(), Box::new(FakeKeys::new()), || START);
        let record = seal(&person("x", 0, START), [0; ID], &[0; KEY]).unwrap();
        book.write(&Book { records: vec![record; MAX_VOICES] }).unwrap();
        assert!(book.store(&person("Ana", 0, START)).unwrap_err().to_string().contains("borra alguna"));
        const { assert!(MAX_VOICES * (ID + KEY) <= 2560) };
    }

    #[test]
    fn recognizes_each_person_once() {
        let known = [person("Ana", 0, 0), person("Luis", 1, 0)];
        let (a, noisy, stranger) = (known[0].embedding.clone(), crate::diarize::tests::voice(0, 3), crate::diarize::tests::voice(5, 1));
        assert_eq!(recognize(&[&noisy, &a, &stranger], &known), [(1, 0)]);
        assert!(recognize(&[&[1.0, 0.0]], &known).is_empty()); // de otro modelo
        assert_eq!(blend(&[1.0], &[0.0, 1.0]), [0.0, 1.0]);
        let mixed = blend(&[1.0, 0.0], &[0.0, 1.0]);
        assert!((mixed[0] - mixed[1]).abs() < 1e-6 && (mixed[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
    }

    #[test]
    fn system_key_store_with_a_simulated_system() {
        // Un almacén simulado por hilo de prueba: no toca el del equipo.
        fn mock() -> Result<keyring::Entry> {
            static STORE: std::sync::LazyLock<Arc<keyring_core::CredentialStore>> =
                std::sync::LazyLock::new(|| keyring_core::mock::Store::new().unwrap());
            Ok(keyring::Entry { inner: keyring_core::Entry::new_in_store(&STORE, "prueba", "x")? })
        }
        fn fail(e: keyring::Error) {
            let entry = mock().unwrap().inner;
            entry.as_any().downcast_ref::<keyring_core::mock::Cred>().unwrap().set_error(e);
        }
        let store = SystemKeyStore { entry: mock };
        assert!(store.load().unwrap().is_empty());
        store.save(&[1, 2, 3]).unwrap();
        assert_eq!(*store.load().unwrap(), [1, 2, 3]);
        fail(keyring::Error::NoStorageAccess("bloqueado".into()));
        assert!(store.load().unwrap_err().to_string().contains("leer"));
        fail(keyring::Error::NoStorageAccess("bloqueado".into()));
        assert!(store.save(&[1]).unwrap_err().to_string().contains("escribir"));
        store.save(&[]).unwrap();
        store.save(&[]).unwrap(); // ya no existe
        assert!(store.load().unwrap().is_empty());
    }

    #[test]
    fn password_errors_are_explained() {
        use robius_authentication::Error;
        assert!(explain(&Error::UserCanceled).contains("cancelado"));
        assert!(explain(&Error::Authentication).contains("no es correcta"));
        assert!(POLKIT_POLICY.contains(&format!("action id=\"{POLKIT_ACTION}\"")));
    }

    /// En un proceso sin los servicios del escritorio: nada se abre ni se guarda.
    #[test]
    #[cfg(target_os = "linux")]
    fn without_system_services_access_is_denied() {
        if std::env::var_os("TRANSCRIPTOR_TEST_NO_BUS").is_some() {
            assert!(system_password().unwrap_err().to_string().contains("--polkit-policy"));
            let error = SystemKeyStore::default().load().unwrap_err();
            assert!(error.to_string().contains("GNOME Keyring"), "{error}");
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "voiceprints::tests::without_system_services_access_is_denied"])
            .env("TRANSCRIPTOR_TEST_NO_BUS", "1")
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/no/existe")
            .env("DBUS_SYSTEM_BUS_ADDRESS", "unix:path=/no/existe")
            .status()
            .unwrap();
        assert!(status.success());
    }
}
