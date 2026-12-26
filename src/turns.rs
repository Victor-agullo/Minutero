//! Reparto de la memoria entre Whisper y el modelo de resúmenes en modo «en serie»:
//! nunca están cargados a la vez y Whisper siempre tiene preferencia.

use std::sync::{Condvar, Mutex, MutexGuard};

use crate::settings::SummaryTiming;

struct State {
    whisper: usize,
    /// Resumen con el modelo cargado. Nunca hay dos a la vez.
    summary: Option<SummaryTiming>,
}

pub struct Turns {
    state: Mutex<State>,
    changed: Condvar,
}

/// Turnos de todo el programa.
pub static TURNS: Turns = Turns::new();

pub struct WhisperTurn(&'static Turns);
pub struct SummaryTurn(&'static Turns);

impl Default for Turns {
    fn default() -> Self {
        Self::new()
    }
}

impl Turns {
    pub const fn new() -> Self {
        Self { state: Mutex::new(State { whisper: 0, summary: None }), changed: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Reserva sitio para Whisper. Si hay un resumen en serie en marcha, espera a que
    /// ceda (consulta [`Turns::whisper_wanted`] varias veces por segundo).
    pub fn whisper(&'static self) -> WhisperTurn {
        let mut state = self.lock();
        state.whisper += 1;
        while state.summary == Some(SummaryTiming::Serial) {
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        WhisperTurn(self)
    }

    /// Turno para un resumen, si no hay otro. En serie, solo si nadie usa Whisper.
    pub fn try_summary(&'static self, timing: SummaryTiming) -> Option<SummaryTurn> {
        let mut state = self.lock();
        let free = state.summary.is_none() && (timing == SummaryTiming::Parallel || state.whisper == 0);
        if free {
            state.summary = Some(timing);
        }
        free.then(|| SummaryTurn(self))
    }

    pub fn whisper_wanted(&self) -> bool {
        self.lock().whisper > 0
    }
}

/// Devuelve al sistema la memoria ya liberada: glibc se la queda por si vuelve a hacer falta.
fn release_memory() {
    // SAFETY: `malloc_trim` no tiene requisitos previos.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

impl Drop for WhisperTurn {
    fn drop(&mut self) {
        release_memory();
        self.0.lock().whisper -= 1;
    }
}

impl Drop for SummaryTurn {
    fn drop(&mut self) {
        self.0.lock().summary = None;
        self.0.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use SummaryTiming::{Parallel, Serial};
    use std::time::Duration;

    #[test]
    fn never_together_and_whisper_goes_first() {
        let t: &'static Turns = Box::leak(Box::default());
        let whisper = t.whisper();
        assert!(t.try_summary(Serial).is_none());
        // En paralelo sí conviven, pero nunca hay dos resúmenes a la vez.
        let parallel = t.try_summary(Parallel).unwrap();
        assert!(t.try_summary(Parallel).is_none());
        drop(t.whisper());
        drop((parallel, whisper));

        let summary = t.try_summary(Serial).unwrap();
        assert!(t.try_summary(Parallel).is_none() && !t.whisper_wanted());
        let waiting = std::thread::spawn(move || drop(t.whisper()));
        while !t.whisper_wanted() {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!waiting.is_finished());
        drop(summary);
        waiting.join().unwrap();
        assert!(t.try_summary(Serial).is_some());
    }
}
