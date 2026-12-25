//! Pruebas con el almacén de claves y el modelo de resúmenes reales. Solo actúan si se
//! piden con una variable de entorno, porque usan servicios del equipo o varios GB.

use transcriptor::settings::SummaryTiming;
use transcriptor::summary::{SummaryJob, SummaryMessage};
use transcriptor::turns::TURNS;
use transcriptor::voiceprints::{Voice, system_book, unix_now};

/// `MINUTERO_TEST_KEYRING=1`: hay que ejecutarla en una sesión D-Bus aparte
/// (`dbus-run-session`) con un almacén vacío, para no tocar el propio.
#[test]
#[ignore = "usa el almacén de credenciales"]
fn voiceprints_with_the_system_key_store() {
    if std::env::var_os("MINUTERO_TEST_KEYRING").is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let book = system_book(dir.path());
    let voice = |name: &str| Voice { name: name.into(), embedding: vec![0.5; 256], last_heard: unix_now() };
    book.store(&voice("Ana")).unwrap();
    book.store(&voice("Luis")).unwrap();
    // Otra ejecución del programa.
    let book = system_book(dir.path());
    assert_eq!(book.unlock(|| Ok(()), 7).unwrap(), [voice("Ana"), voice("Luis")]);
    book.forget("ana").unwrap();
    assert_eq!(book.open_all().unwrap().len(), 1);
    book.forget_all().unwrap();
    assert!(book.open_all().unwrap().is_empty());
}

/// `MINUTERO_TEST_LLM`: carpeta de datos (con `models/` y `llm/`; lo que falte se descarga).
/// `MINUTERO_TEST_TEXT`: archivo con la transcripción.
#[test]
#[ignore = "usa un modelo de varios GB"]
fn summary_with_the_real_model() {
    let (Some(data), Ok(text)) = (std::env::var_os("MINUTERO_TEST_LLM"), std::env::var("MINUTERO_TEST_TEXT")) else {
        return;
    };
    let text = std::fs::read_to_string(text).unwrap();
    let model = transcriptor::llm::model(&std::env::var("MINUTERO_TEST_LLM_MODEL").unwrap_or_default());
    let timing = match std::env::var_os("MINUTERO_TEST_SERIAL") {
        Some(_) => SummaryTiming::Serial,
        None => SummaryTiming::Parallel,
    };
    let began = std::time::Instant::now();
    let mut job = SummaryJob::start((&data).into(), std::path::Path::new(&data).join("models"), model, timing, "en español".into(), &TURNS);
    job.send(text);
    job.finish();
    for message in &job.rx {
        match message {
            SummaryMessage::Status(s) => println!("· {s}"),
            SummaryMessage::Error(e) => panic!("{e}"),
            SummaryMessage::Done(s) => {
                println!("{} · {timing:?} · {:.0} s\n{s}", model.label, began.elapsed().as_secs_f64());
                for section in ["### Resumen", "### Acuerdos", "### Tareas", "### Temas pendientes"] {
                    assert!(s.contains(section), "falta {section}");
                }
            }
        }
    }
}
