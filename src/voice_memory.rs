//! Enlace entre la interfaz y las huellas de voz guardadas.
//!
//! El almacén de credenciales y el diálogo de contraseña pueden tardar, así que todo
//! se hace, en orden, en un hilo propio. Ese hilo también borra las huellas caducadas
//! al arrancar y cada hora.

use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use crate::data::SpeakerInfo;
use crate::diarize::SpeakerVoice;
use crate::voiceprints::{Voice, VoiceBook, blend, find, recognize, same_name, unix_now};

const PURGE_EVERY: Duration = Duration::from_secs(3600);
/// Sin uso durante este tiempo, las huellas descifradas se borran de la memoria.
pub const AUTO_LOCK: Duration = Duration::from_secs(600);
/// Ventanas de voz (0,75 s cada una) para reconocer a alguien y para guardar su huella.
const MIN_TO_RECOGNIZE: usize = 3;
const MIN_TO_SAVE: usize = 8;

type Job = Box<dyn FnOnce(&VoiceBook) -> Result<Outcome> + Send>;

enum Outcome {
    Unlocked(Vec<Voice>, String),
    Message(String),
}

struct Reply {
    result: Result<Outcome>,
    count: usize,
    /// Responde a una petición (no a la purga periódica).
    requested: bool,
}

/// Voces oídas en una sesión y lo que se ha guardado de ellas.
#[derive(Default)]
pub struct HeardVoices {
    pub voices: Vec<SpeakerVoice>,
    saved: HashMap<usize, Saved>,
}

struct Saved {
    name: String,
    /// Huella que había con ese nombre antes de la sesión.
    previous: Option<Voice>,
}

pub struct VoiceMemory {
    jobs: Sender<Job>,
    replies: Receiver<Reply>,
    authenticate: fn() -> Result<()>,
    days: Arc<AtomicU8>,
    /// Huellas descifradas, o `None` si están bloqueadas.
    pub voices: Option<Vec<Voice>>,
    /// Texto del cuadro «nombre».
    pub query: String,
    pub status: String,
    pub count: usize,
    pending: usize,
    last_used: Instant,
}

impl VoiceMemory {
    pub fn new(book: VoiceBook, authenticate: fn() -> Result<()>, days: u8) -> Self {
        let (jobs, inbox) = channel::<Job>();
        let (outbox, replies) = channel();
        let days = Arc::new(AtomicU8::new(days));
        let (limit, count) = (days.clone(), book.count());
        std::thread::spawn(move || work(&book, &inbox, &outbox, &limit, PURGE_EVERY));
        Self {
            jobs, replies, authenticate, days, count,
            voices: None,
            query: String::new(),
            status: String::new(),
            pending: 0,
            last_used: Instant::now(),
        }
    }

    pub fn is_busy(&self) -> bool {
        self.pending > 0
    }

    fn submit(&mut self, job: impl FnOnce(&VoiceBook) -> Result<Outcome> + Send + 'static) {
        self.pending += 1;
        let _ = self.jobs.send(Box::new(job));
    }

    /// Recoge resultados. Devuelve `true` si se acaban de desbloquear las huellas.
    /// `in_use`: hay una transcripción en marcha que las necesita.
    pub fn poll(&mut self, in_use: bool) -> bool {
        let mut unlocked = false;
        while let Ok(reply) = self.replies.try_recv() {
            self.pending -= reply.requested as usize;
            self.count = reply.count;
            match reply.result {
                Ok(Outcome::Unlocked(voices, message)) => {
                    self.voices = Some(voices);
                    self.status = message;
                    self.last_used = Instant::now();
                    unlocked = true;
                }
                Ok(Outcome::Message(message)) => self.status = message,
                Err(e) => {
                    // Lo que hay en memoria puede no coincidir con lo guardado.
                    self.voices = None;
                    self.status = format!("❌ {e:#}");
                }
            }
        }
        if in_use {
            self.last_used = Instant::now();
        } else if self.last_used.elapsed() > AUTO_LOCK {
            self.lock();
        }
        unlocked
    }

    pub fn lock(&mut self) {
        self.voices = None;
    }

    /// Pide la contraseña del sistema y descifra las huellas.
    pub fn unlock(&mut self) {
        let (authenticate, days) = (self.authenticate, self.days.load(Ordering::Relaxed));
        self.status = "🔑 Escribe tu contraseña en la ventana del sistema...".into();
        self.submit(move |book| {
            let voices = book.unlock(authenticate, days)?;
            let message = format!("🔓 {} huella(s) de voz disponibles", voices.len());
            Ok(Outcome::Unlocked(voices, message))
        });
    }

    /// Cambia la caducidad. Lo que ya la supera se borra en el momento.
    pub fn set_days(&mut self, days: u8) {
        self.days.store(days, Ordering::Relaxed);
        if let Some(voices) = &mut self.voices {
            voices.retain(|v| v.days_left(unix_now(), days) > 0);
        }
        self.submit(move |book| {
            let removed = book.purge_expired(days)?;
            Ok(Outcome::Message(format!("Caducidad: {days} día(s). Huellas borradas: {removed}")))
        });
    }

    /// Botón junto al cuadro de texto: sin nombre borra todas las huellas; con nombre, esa.
    pub fn delete(&mut self) {
        let name = self.query.trim().to_string();
        if name.is_empty() {
            if let Some(voices) = &mut self.voices {
                voices.clear();
            }
            self.submit(|book| {
                book.forget_all()?;
                Ok(Outcome::Message("🗑 Borradas todas las huellas de voz".into()))
            });
            return;
        }
        // Los nombres están cifrados: hace falta la contraseña si aún no se ha dado.
        let (authenticate, days) = (self.authenticate, self.days.load(Ordering::Relaxed));
        let locked = self.voices.is_none();
        self.submit(move |book| {
            let mut voices = if locked { book.unlock(authenticate, days)? } else { book.open_all()? };
            if find(&voices, &name).is_none() {
                return Ok(Outcome::Unlocked(voices, format!("No hay ninguna huella de voz de «{name}»")));
            }
            book.forget(&name)?;
            voices.retain(|v| !same_name(&v.name, &name));
            Ok(Outcome::Unlocked(voices, format!("🗑 Borrada la huella de voz de «{name}»")))
        });
    }

    /// Pone nombre a los hablantes cuya voz está guardada, salvo a los que ya ha
    /// nombrado el usuario.
    pub fn name_speakers(&self, heard: &HeardVoices, speakers: &mut [SpeakerInfo]) {
        let Some(voices) = &self.voices else { return };
        let taken: Vec<String> = speakers.iter().filter(|s| s.is_named()).map(|s| s.label.clone()).collect();
        let free: Vec<Voice> = voices.iter().filter(|v| !taken.iter().any(|t| same_name(t, &v.name))).cloned().collect();
        for s in speakers.iter_mut().filter(|s| s.recognized) {
            *s = SpeakerInfo::new(s.id);
        }
        let candidates: Vec<&SpeakerVoice> = heard.voices.iter()
            .filter(|v| v.windows >= MIN_TO_RECOGNIZE && speakers.get(v.speaker).is_some_and(SpeakerInfo::is_unnamed))
            .collect();
        let embeddings: Vec<&[f32]> = candidates.iter().map(|v| v.embedding.as_slice()).collect();
        for (c, v) in recognize(&embeddings, &free) {
            let speaker = &mut speakers[candidates[c].speaker];
            speaker.label = free[v].name.clone();
            speaker.recognized = true;
        }
    }

    /// Guarda las voces con nombre (las desconocidas nunca se guardan). Se puede llamar
    /// varias veces por sesión: solo actúa sobre lo que ha cambiado.
    pub fn remember(&mut self, heard: &mut HeardVoices, speakers: &[SpeakerInfo]) {
        let Some(mut known) = self.voices.take() else { return };
        let mut short = Vec::new();
        for voice in &heard.voices {
            let Some(speaker) = speakers.get(voice.speaker) else { continue };
            let name = speaker.label.trim().to_string();
            let named = speaker.is_named() || speaker.recognized;
            if heard.saved.get(&voice.speaker).is_some_and(|s| named && s.name == name) {
                continue;
            }
            // Se ha cambiado el nombre después de guardar: se deshace lo guardado, salvo que
            // la huella se haya borrado entretanto (deshacerlo la recuperaría).
            if let Some(old) = heard.saved.remove(&voice.speaker)
                && find(&known, &old.name).is_some()
            {
                known.retain(|v| !same_name(&v.name, &old.name));
                known.extend(old.previous.clone());
                self.submit(move |book| {
                    match &old.previous {
                        Some(previous) => book.store(previous)?,
                        None => book.forget(&old.name)?,
                    }
                    Ok(Outcome::Message(String::new()))
                });
            }
            if !named {
                continue;
            }
            if voice.windows < MIN_TO_SAVE {
                short.push(name);
                continue;
            }
            let previous = find(&known, &name).cloned();
            let updated = Voice {
                embedding: match &previous {
                    Some(p) => blend(&p.embedding, &voice.embedding),
                    None => voice.embedding.clone(),
                },
                name: name.clone(),
                last_heard: unix_now(),
            };
            known.retain(|v| !same_name(&v.name, &name));
            known.push(updated.clone());
            heard.saved.insert(voice.speaker, Saved { name: name.clone(), previous });
            self.submit(move |book| {
                book.store(&updated)?;
                Ok(Outcome::Message(format!("🔒 Huella de voz de «{name}» guardada")))
            });
        }
        if !short.is_empty() {
            self.status = format!("Muy poca voz para guardar la huella de: {}", short.join(", "));
        }
        self.voices = Some(known);
    }
}

fn work(book: &VoiceBook, inbox: &Receiver<Job>, outbox: &Sender<Reply>, days: &AtomicU8, every: Duration) {
    loop {
        match book.purge_expired(days.load(Ordering::Relaxed)) {
            Ok(0) => {}
            result => {
                let result = result.map(|n| Outcome::Message(format!("Huellas de voz caducadas y borradas: {n}")));
                let _ = outbox.send(Reply { result, count: book.count(), requested: false });
            }
        }
        let next = Instant::now() + every;
        loop {
            match inbox.recv_timeout(next.saturating_duration_since(Instant::now())) {
                Ok(job) => {
                    let result = job(book);
                    let _ = outbox.send(Reply { result, count: book.count(), requested: true });
                }
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::diarize::tests::voice;
    use crate::voiceprints::tests::{FakeKeys, person};
    use anyhow::bail;

    pub fn memory(dir: &std::path::Path) -> (VoiceMemory, FakeKeys) {
        let keys = FakeKeys::new();
        (VoiceMemory::new(VoiceBook::new(dir, Box::new(keys.clone()), unix_now), || Ok(()), 7), keys)
    }

    pub fn settle(m: &mut VoiceMemory) {
        while m.is_busy() {
            m.poll(false);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    pub fn heard(who: &[(usize, usize)]) -> HeardVoices {
        let voices = who.iter().enumerate()
            .map(|(speaker, &(w, windows))| SpeakerVoice { speaker, embedding: voice(w, 1), windows })
            .collect();
        HeardVoices { voices, ..Default::default() }
    }

    fn speakers(n: usize) -> Vec<SpeakerInfo> {
        (0..n).map(SpeakerInfo::new).collect()
    }

    fn known(m: &VoiceMemory) -> Vec<&str> {
        m.voices.iter().flatten().map(|v| v.name.as_str()).collect()
    }

    #[test]
    fn a_deleted_voice_does_not_come_back() {
        let dir = tempfile::tempdir().unwrap();
        let (mut m, _) = memory(dir.path());
        m.unlock();
        settle(&mut m);
        let mut people = speakers(1);
        people[0].label = "Ana".into();
        m.remember(&mut heard(&[(0, 20)]), &people);
        // En la segunda reunión se la reconoce y se actualiza su huella.
        let (mut second, mut people) = (heard(&[(0, 20)]), speakers(1));
        m.name_speakers(&second, &mut people);
        m.remember(&mut second, &people);
        settle(&mut m);
        assert_eq!((people[0].label.as_str(), m.count), ("Ana", 1));

        m.query = "Ana".into();
        m.delete();
        settle(&mut m);
        m.name_speakers(&second, &mut people);
        m.remember(&mut second, &people);
        settle(&mut m);
        assert_eq!((known(&m).len(), m.count), (0, 0));
    }

    #[test]
    fn named_voices_are_recognized_in_the_next_meeting() {
        let dir = tempfile::tempdir().unwrap();
        let (mut m, _) = memory(dir.path());
        let (mut first, mut people) = (heard(&[(0, 20), (1, 20), (2, 4), (9, 20)]), speakers(3));
        people[0].label = "Ana".into();
        people[2].label = "Eva".into();
        // Sin desbloquear no se guarda nada.
        m.remember(&mut first, &people);
        assert!(!m.is_busy());

        m.unlock();
        settle(&mut m);
        m.remember(&mut first, &people);
        assert!(m.status.contains("Eva"), "voz insuficiente");
        settle(&mut m);
        assert_eq!((known(&m), m.count), (vec!["Ana"], 1), "las voces sin nombre no se guardan");
        m.remember(&mut first, &people);
        assert!(!m.is_busy(), "no debe guardar dos veces lo mismo");

        // Otra reunión: Ana habla la segunda.
        let (second, mut people) = (heard(&[(3, 20), (0, 5), (0, 1)]), speakers(3));
        m.name_speakers(&second, &mut people);
        assert_eq!(people[1].label, "Ana");
        assert!(people[1].recognized && !people[0].recognized && !people[2].recognized);
        // Si al oír más resulta no ser ella, se retira el nombre.
        m.name_speakers(&heard(&[(3, 20), (4, 9)]), &mut people);
        assert_eq!(people[1].label, "Speaker 2");
        // Un nombre puesto a mano manda.
        people[0].label = "ana".into();
        m.name_speakers(&second, &mut people);
        assert!(!people[1].recognized);
        m.lock();
        m.name_speakers(&second, &mut people);
    }

    #[test]
    fn renaming_undoes_what_was_saved() {
        let dir = tempfile::tempdir().unwrap();
        let (mut m, _) = memory(dir.path());
        m.unlock();
        settle(&mut m);
        let mut people = speakers(1);
        people[0].label = "Ana".into();
        m.remember(&mut heard(&[(0, 20)]), &people);
        settle(&mut m);
        let original = m.voices.as_ref().unwrap()[0].embedding.clone();

        // En la siguiente sesión se confunde a Luis con Ana, y luego se corrige.
        let mut session = heard(&[(1, 20)]);
        m.remember(&mut session, &people);
        settle(&mut m);
        assert_ne!(m.voices.as_ref().unwrap()[0].embedding, original);
        people[0].label = "Lu".into();
        m.remember(&mut session, &people);
        people[0].label = "Luis".into();
        m.remember(&mut session, &people);
        settle(&mut m);
        m.unlock();
        settle(&mut m);
        let mut names = known(&m);
        names.sort();
        assert_eq!(names, ["Ana", "Luis"]);
        assert_eq!(find(m.voices.as_ref().unwrap(), "Ana").unwrap().embedding, original);

        people[0] = SpeakerInfo::new(0);
        m.remember(&mut session, &people);
        settle(&mut m);
        assert_eq!((known(&m), m.count), (vec!["Ana"], 1));
    }

    #[test]
    fn the_button_deletes_one_or_all() {
        let dir = tempfile::tempdir().unwrap();
        let (mut m, keys) = memory(dir.path());
        let book = VoiceBook::new(dir.path(), Box::new(keys.clone()), unix_now);
        for (i, name) in ["Ana", "Luis", "Eva"].iter().enumerate() {
            book.store(&person(name, i, unix_now())).unwrap();
        }
        m.query = "ana ".into();
        m.delete(); // bloqueado: pide la contraseña antes
        settle(&mut m);
        assert_eq!((known(&m), m.count), (vec!["Luis", "Eva"], 2));
        assert_eq!(m.query, "ana ", "un segundo clic no debe convertirse en borrar todas");
        m.delete();
        settle(&mut m);
        assert!(m.status.contains("No hay ninguna"));

        m.query = " ".into();
        m.delete();
        settle(&mut m);
        assert_eq!((m.count, known(&m).len()), (0, 0));
        m.lock();
        m.delete();
        settle(&mut m);
        assert!(m.status.contains("todas"));

        // Un fallo se muestra y bloquea.
        *keys.0.lock().unwrap() = None;
        m.voices = Some(vec![]);
        m.delete();
        settle(&mut m);
        assert!(m.status.starts_with('❌') && m.voices.is_none());
    }

    #[test]
    fn expired_voices_are_deleted_without_a_password() {
        let dir = tempfile::tempdir().unwrap();
        let (mut m, keys) = memory(dir.path());
        m.authenticate = || bail!("no");
        let book = VoiceBook::new(dir.path(), Box::new(keys.clone()), unix_now);
        let old = person("Ana", 0, unix_now() - 3 * 24 * 3600);
        book.store(&old).unwrap();
        m.voices = Some(vec![old]);
        m.set_days(3);
        assert!(known(&m).is_empty());
        settle(&mut m);
        assert_eq!(m.count, 0);
        m.unlock();
        settle(&mut m);
        assert!(m.voices.is_none() && m.status.contains("no"));
        m.set_days(7); // bloqueadas
        settle(&mut m);

        // Purga periódica, sin que nadie la pida.
        book.store(&person("Luis", 1, unix_now() - 8 * 24 * 3600)).unwrap();
        let (jobs, inbox) = channel();
        let (outbox, replies) = channel();
        let worker = std::thread::spawn(move || work(&book, &inbox, &outbox, &AtomicU8::new(7), Duration::from_millis(20)));
        m.replies = replies;
        while !m.status.contains("caducadas") {
            m.poll(true);
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(60)); // alguna vuelta más
        drop(jobs);
        worker.join().unwrap();
    }

    #[test]
    fn locks_itself_when_unused() {
        let dir = tempfile::tempdir().unwrap();
        let (mut m, _) = memory(dir.path());
        m.voices = Some(vec![]);
        let Some(long_ago) = Instant::now().checked_sub(AUTO_LOCK + Duration::from_secs(1)) else { return };
        m.last_used = long_ago;
        m.poll(true);
        assert!(m.voices.is_some());
        m.last_used = long_ago;
        m.poll(false);
        assert!(m.voices.is_none());
    }
}
