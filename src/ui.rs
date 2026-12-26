use anyhow::{Result, anyhow};
use chrono::Local;
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::thread;
use std::time::Duration;

use crate::audio::audio_thread_main;
use crate::capture;
use crate::data::{
    AudioMessage, DeviceInfo, DiarizeConfig, DiarizeMode, InterlocutorProfile,
    LanguageConfig, LiveLine, SourceType, SpeakerInfo, TimelineEntry, TranscriptSegment,
    View, VideoMessage, SPEAKER_COLORS, SOURCE_LANGUAGES, speaker_names,
};
use crate::models::{self, WHISPER_MODELS, default_whisper_model};
use crate::paths::Env;
use crate::settings::{MAX_VOICE_DAYS, Settings, SummaryTiming};
use crate::summary::{self, SummaryJob, SummaryMessage};
use crate::system_audio::{LoopbackInfo, LoopbackStatus, check_loopback_status};
use crate::turns::TURNS;
use crate::video::video_transcription_thread;
use crate::voice_memory::{AUTO_LOCK, HeardVoices, VoiceMemory};
use crate::voiceprints::{system_book, system_password, unix_now};
use crate::llm;

/// Últimas líneas que no se resumen todavía: su hablante aún puede corregirse.
const UNSETTLED_LINES: usize = 10;

/// Resumen de una transcripción.
#[derive(Default)]
pub struct Summary {
    pub job: Option<SummaryJob>,
    pub status: String,
    pub text: String,
    /// Nº de líneas ya enviadas al modelo.
    sent: usize,
    /// Minuta a la que añadir el resumen.
    minute: Option<PathBuf>,
}

impl Summary {
    /// Envía las líneas nuevas en partes completas; con `last`, también el resto.
    fn feed(&mut self, lines: &[String], last: bool) {
        let Some(job) = self.job.as_mut().filter(|j| j.is_open()) else { return };
        if last {
            job.send(lines.get(self.sent..).unwrap_or_default().join("\n"));
            self.sent = lines.len();
            job.finish();
            return;
        }
        let settled = lines.len().saturating_sub(UNSETTLED_LINES);
        let mut size = 0;
        for i in self.sent..settled {
            let line = summary::text_size(&lines[i]);
            if size > 0 && size + line > summary::PART_SIZE {
                job.send(lines[self.sent..i].join("\n"));
                (self.sent, size) = (i, 0);
            }
            size += line;
        }
    }

    /// Recoge el resultado y lo añade a la minuta.
    fn poll(&mut self, speakers: &[SpeakerInfo]) {
        let Some(job) = &self.job else { return };
        loop {
            let message = match job.rx.try_recv() {
                Ok(message) => message,
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => SummaryMessage::Error("se ha interrumpido".into()),
            };
            match message {
                SummaryMessage::Status(s) => self.status = format!("📝 {s}"),
                SummaryMessage::Error(e) => {
                    self.status = format!("❌ No se ha podido hacer el resumen: {e}");
                    self.job = None;
                    return;
                }
                SummaryMessage::Done(text) => {
                    self.job = None;
                    self.status = "✅ Resumen terminado".into();
                    if let Some(path) = self.minute.take() && !text.is_empty()
                        && let Err(e) = append(&path, &summary::section(&text, speakers))
                    {
                        self.status = format!("❌ No se pudo añadir el resumen a la minuta: {e}");
                    }
                    self.text = text;
                    return;
                }
            }
        }
    }
}

enum ModelsMove {
    Status(String),
    Done(Result<()>),
}

/// Nombre para los lectores de pantalla de un control sin texto propio al lado.
fn name_control(control: &egui::Response, name: &str) {
    control.ctx.accesskit_node_builder(control.id, |node| node.set_label(name));
}

/// Espacio bajo los textos para los botones que van al final de la pestaña.
fn text_area_height(ui: &egui::Ui) -> f32 {
    let footer = ui.spacing().interact_size.y + 2.0 * ui.spacing().item_spacing.y;
    (ui.available_height() - footer).max(80.0)
}

fn append(path: &Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::OpenOptions::new().append(true).open(path)?.write_all(text.as_bytes())
}

pub struct TranscriptorApp {
    // ── Navegación ─────────────────────────────────────────────────────────
    pub current_view: View,

    // ── Entorno ────────────────────────────────────────────────────────────
    pub env: Env,
    /// Diálogo para elegir archivo (sustituible en las pruebas).
    pub pick_file: fn() -> Option<PathBuf>,
    pub pick_folder: fn() -> Option<PathBuf>,

    // ── Carpeta de modelos ─────────────────────────────────────────────────
    /// Texto del cuadro; se aplica al terminar de editarlo.
    models_edit: String,
    models_status: String,
    /// Carpeta anterior, si aún quedan modelos en ella.
    old_models_dir: Option<PathBuf>,
    /// Traslado de modelos en marcha.
    models_move: Option<Receiver<ModelsMove>>,

    // ── Transcripción en tiempo real ───────────────────────────────────────
    pub live_lines: Vec<LiveLine>,
    pub status_message: String,
    pub model_name: String,
    pub is_running: bool,
    /// Se ha pulsado «Detener» y se está transcribiendo lo que quedaba.
    pub is_stopping: bool,
    pub all_input_devices: Vec<DeviceInfo>,
    pub all_output_devices: Vec<DeviceInfo>,
    pub interlocutors: Vec<InterlocutorProfile>,
    pub output_dir: String,
    pub ui_rx: Option<Receiver<AudioMessage>>,
    pub stop_signal: Option<Arc<AtomicBool>>,

    // ── Configuración de idioma (global) ───────────────────────────────────
    pub lang_config: LanguageConfig,

    // ── Loopback ───────────────────────────────────────────────────────────
    pub loopback_info: Option<LoopbackInfo>,
    pub show_loopback_setup: bool,

    // ── Diarización ────────────────────────────────────────────────────────
    pub diarize_config: DiarizeConfig,
    /// Speakers detectados en tiempo real (para la pestaña Transcripción).
    pub rt_speakers: Vec<SpeakerInfo>,
    rt_heard: HeardVoices,

    // ── Opciones que se conservan ──────────────────────────────────────────
    pub settings: Settings,
    pub voice_memory: VoiceMemory,
    pub rt_summary: Summary,
    pub video_summary: Summary,
    /// Resúmenes de sesiones anteriores que aún no han terminado.
    old_summaries: Vec<(Summary, Vec<SpeakerInfo>)>,
    /// Descarga anticipada del modelo de resúmenes.
    pub llm_download: Summary,

    // ── Transcripción de vídeo ─────────────────────────────────────────────
    pub video_file_path: Option<String>,
    pub video_segments: Vec<TranscriptSegment>,
    pub video_status: String,
    pub video_progress: f32,
    pub video_is_running: bool,
    pub video_rx: Option<Receiver<VideoMessage>>,
    pub video_stop_signal: Option<Arc<AtomicBool>>,
    /// Speakers detectados en vídeo.
    pub video_speakers: Vec<SpeakerInfo>,
    video_heard: HeardVoices,
    /// Timeline de diarización para la visualización.
    pub video_timeline: Vec<TimelineEntry>,
    pub video_total_duration: f64,
    /// Aviso de diarización (persiste aunque Whisper sobreescriba video_status).
    pub video_diarize_warning: String,
}

impl Default for TranscriptorApp {
    fn default() -> Self {
        Self::new(Env::current(), capture::input_devices(), capture::output_devices())
    }
}

impl TranscriptorApp {
    pub fn new(mut env: Env, inputs: Vec<DeviceInfo>, outputs: Vec<DeviceInfo>) -> Self {
        let data = env.data_dir();
        let settings = Settings::load(&data);
        env.custom_models = settings.models_dir.clone();
        let mut app = Self {
            voice_memory: VoiceMemory::new(system_book(&data), system_password, settings.voice_days),
            settings,
            rt_heard: HeardVoices::default(),
            video_heard: HeardVoices::default(),
            rt_summary: Summary::default(),
            video_summary: Summary::default(),
            old_summaries: Vec::new(),
            llm_download: Summary::default(),
            current_view: View::Transcription,
            pick_file: pick_media_file,
            pick_folder: pick_models_folder,
            models_edit: env.models_dir().to_string_lossy().into_owned(),
            models_status: String::new(),
            old_models_dir: None,
            models_move: None,
            live_lines: Vec::new(),
            status_message: String::from("Presiona 'Iniciar Captura' para comenzar."),
            model_name: default_whisper_model(&env.models_dir()),
            is_running: false,
            is_stopping: false,
            all_input_devices: inputs,
            all_output_devices: outputs,
            interlocutors: Vec::new(),
            output_dir: env.minutes_dir().to_string_lossy().into_owned(),
            env,
            ui_rx: None,
            stop_signal: None,
            lang_config: LanguageConfig::default(),
            loopback_info: None,
            show_loopback_setup: false,
            diarize_config: DiarizeConfig::default(),
            rt_speakers: Vec::new(),
            video_file_path: None,
            video_segments: Vec::new(),
            video_status: String::from("Selecciona un archivo de vídeo o audio."),
            video_progress: 0.0,
            video_is_running: false,
            video_rx: None,
            video_stop_signal: None,
            video_speakers: Vec::new(),
            video_timeline: Vec::new(),
            video_total_duration: 0.0,
            video_diarize_warning: String::new(),
        };
        if !app.all_input_devices.is_empty() {
            app.add_new_profile(SourceType::Input);
        }
        if app.all_output_devices.is_empty() {
            app.open_loopback_setup();
        }
        app
    }
}

fn pick_models_folder() -> Option<PathBuf> {
    rfd::FileDialog::new().pick_folder()
}

/// Comprueba que se puede escribir en la carpeta.
fn check_writable(dir: &Path) -> std::io::Result<()> {
    let probe = dir.join(format!(".transcriptor-{}", std::process::id()));
    std::fs::write(&probe, "")?;
    std::fs::remove_file(probe)
}

fn pick_media_file() -> Option<PathBuf> {
    rfd::FileDialog::new()
        // Filtros separados: en Linux/GTK un único grupo con muchas
        // extensiones a veces no muestra todos los archivos correctamente.
        .add_filter("Vídeo", &["mp4", "mkv", "avi", "mov", "webm", "m4v", "ts", "wmv"])
        .add_filter("Audio", &["mp3", "wav", "flac", "ogg", "m4a", "aac", "opus", "wma", "aiff"])
        .add_filter("Todos los archivos", &["*"])
        .pick_file()
}

/// Hablantes tal como se le dan al modelo de resúmenes: sin nombres.
fn anonymous(speaker: Option<usize>, also: Option<usize>) -> Option<String> {
    let first = format!("Speaker {}", speaker? + 1);
    Some(match also {
        Some(second) => format!("{first} y Speaker {}", second + 1),
        None => first,
    })
}

impl eframe::App for TranscriptorApp {
    // eframe 0.34: firma corregida — recibe &mut egui::Ui en lugar de &egui::Context.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_messages();

        // egui 0.34: Panel::top/central + show_inside(ui) en lugar de TopBottomPanel + show(ctx)
        egui::Panel::top("top_panel").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.current_view, View::Transcription, "🎤 Transcripción");
                ui.selectable_value(&mut self.current_view, View::Video, "🎬 Vídeo");
                ui.selectable_value(&mut self.current_view, View::Settings, "⚙ Configuración");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(10.0);
                    ui.label(format!("Modelo: ggml-{}.bin", self.model_name));
                    if self.diarize_config.enabled {
                        ui.colored_label(egui::Color32::from_rgb(66, 133, 244), "🔊 Diarización");
                    }
                });
            });
        });

        egui::CentralPanel::default().show(ui, |ui| {
            match self.current_view {
                View::Transcription => self.transcriber_ui(ui),
                View::Video => self.video_ui(ui),
                View::Settings => self.settings_ui(ui),
            }
        });

        if self.show_loopback_setup {
            self.show_loopback_dialog(ui.ctx());
        }

        // Mientras hay trabajo en marcha se consulta periódicamente; en reposo
        // solo se redibuja al interactuar.
        if self.is_running || self.video_is_running || self.voice_memory.is_busy() || self.is_summarizing()
            || self.models_move.is_some()
        {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        } else if self.voice_memory.voices.is_some() {
            // Para bloquear las huellas a su hora aunque nadie toque la ventana.
            ui.ctx().request_repaint_after(AUTO_LOCK + Duration::from_secs(1));
        }
    }
}

impl TranscriptorApp {
    // ── Mensajes de los hilos de trabajo ──────────────────────────────────

    fn poll_messages(&mut self) {
        // ── Procesar mensajes de audio en tiempo real ──────────────────────
        // Recopilar mensajes primero para evitar conflicto de borrows
        let audio_msgs: Vec<AudioMessage> = self.ui_rx.as_ref()
            .map(|rx| std::iter::from_fn(|| rx.try_recv().ok()).collect())
            .unwrap_or_default();

        for msg in audio_msgs {
            match msg {
                AudioMessage::Status(s) => self.status_message = s,
                AudioMessage::Line { id, name, text, speaker_id, also } => {
                    for sid in speaker_id.into_iter().chain(also) {
                        self.ensure_rt_speaker(sid);
                    }
                    self.live_lines.push(LiveLine { id, name, text, speaker_id, also });
                }
                AudioMessage::Speakers(corrections) => {
                    for c in corrections {
                        self.ensure_rt_speaker(c.speaker);
                        if let Some(line) = self.live_lines.iter_mut().find(|l| l.id == c.line) {
                            line.speaker_id = Some(c.speaker);
                            line.also = c.also;
                        }
                    }
                }
                AudioMessage::Voices(voices) => {
                    self.rt_heard.voices = voices;
                    self.name_speakers();
                }
                AudioMessage::Finished => self.finish_capture(),
                AudioMessage::Error(e) => self.status_message = format!("❌ Error: {}", e),
            }
        }

        // ── Procesar mensajes de vídeo ─────────────────────────────────────
        let video_msgs: Vec<VideoMessage> = self.video_rx.as_ref()
            .map(|rx| std::iter::from_fn(|| rx.try_recv().ok()).collect())
            .unwrap_or_default();

        for msg in video_msgs {
            match msg {
                VideoMessage::Status(s) => self.video_status = s,
                VideoMessage::Progress(p) => self.video_progress = p,
                VideoMessage::Segment { timestamp, time_secs, duration_secs, text, speaker_id, also } => {
                    for sid in speaker_id.into_iter().chain(also) {
                        self.ensure_video_speaker(sid);
                    }
                    self.video_segments.push(TranscriptSegment {
                        timestamp,
                        time_secs,
                        duration_secs,
                        text,
                        speaker_id,
                        also,
                    });
                }
                VideoMessage::Voices(voices) => self.video_heard.voices = voices,
                VideoMessage::Timeline { entries, num_speakers, total_duration } => {
                    self.video_timeline = entries;
                    self.video_total_duration = total_duration;
                    for i in 0..num_speakers {
                        self.ensure_video_speaker(i);
                    }
                    self.name_speakers();
                }
                VideoMessage::Done => {
                    if self.video_is_running {
                        self.video_is_running = false;
                        self.video_status = "✅ Transcripción completada.".into();
                        self.remember_voices();
                        self.start_summary(true);
                        match self.save_video_transcript() {
                            Ok(path) => self.video_summary.minute = Some(path),
                            Err(e) => self.video_status = format!("❌ Error al guardar: {:?}", e),
                        }
                        let lines = self.video_summary_lines();
                        self.video_summary.feed(&lines, true);
                    }
                }
                VideoMessage::Error(e) => {
                    self.video_is_running = false;
                    self.video_summary = Summary::default();
                    self.video_status = format!("❌ Error: {}", e);
                }
                VideoMessage::DiarizeWarning(w) => {
                    self.video_diarize_warning = w;
                }
            }
        }

        self.poll_voices();
        self.poll_summaries();
        self.poll_models_move();
    }

    // ── Carpeta de modelos ────────────────────────────────────────────────

    /// Motivo por el que no se pueden usar los modelos ahora, si lo hay.
    fn models_problem(&self) -> Option<String> {
        if self.models_move.is_some() {
            return Some("❌ Espera a que terminen de moverse los modelos.".into());
        }
        // Con el disco desconectado no se debe descargar todo otra vez en otro sitio.
        let dir = self.env.custom_models.as_ref().filter(|d| !d.is_dir())?;
        Some(format!("❌ No se encuentra la carpeta de modelos {}. ¿Está conectado el disco?", dir.display()))
    }

    /// Cambia la carpeta de modelos. Vacío: la de por defecto.
    fn set_models_dir(&mut self, text: &str) {
        let old = self.env.models_dir();
        let custom = Some(PathBuf::from(text.trim())).filter(|d| !d.as_os_str().is_empty());
        let new = custom.clone().unwrap_or_else(|| self.env.default_models_dir());
        if new != old {
            let usable = if new.is_absolute() {
                std::fs::create_dir_all(&new).and_then(|()| check_writable(&new)).map_err(|e| e.to_string())
            } else {
                Err("escribe la ruta completa".into())
            };
            match usable {
                Ok(()) => {
                    self.env.custom_models = custom.clone();
                    self.settings.models_dir = custom;
                    self.save_settings();
                    self.models_status = "✅ Los modelos se buscarán y descargarán aquí.".into();
                    self.old_models_dir = Some(old).filter(|d| !models::downloaded(d).is_empty());
                }
                Err(e) => self.models_status = format!("❌ No se puede usar {}: {e}", new.display()),
            }
        }
        self.models_edit = self.env.models_dir().to_string_lossy().into_owned();
    }

    fn start_models_move(&mut self, from: PathBuf) {
        let (tx, rx) = channel();
        let to = self.env.models_dir();
        self.models_move = Some(rx);
        thread::spawn(move || {
            let result = models::move_all(&from, &to, &|s| {
                let _ = tx.send(ModelsMove::Status(s));
            });
            let _ = tx.send(ModelsMove::Done(result));
        });
    }

    fn poll_models_move(&mut self) {
        while let Some(message) = self.models_move.as_ref().and_then(|rx| rx.try_recv().ok()) {
            match message {
                ModelsMove::Status(s) => self.models_status = format!("⏳ {s} No cierres el programa."),
                ModelsMove::Done(result) => {
                    self.models_move = None;
                    self.old_models_dir = self.old_models_dir.take().filter(|d| !models::downloaded(d).is_empty());
                    self.models_status = match result {
                        Ok(()) => "✅ Modelos movidos.".into(),
                        Err(e) => format!("❌ {e:#}"),
                    };
                }
            }
        }
    }

    fn models_settings_ui(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("💾 Carpeta de los modelos").strong());
        ui.add_space(4.0);
        let busy = self.is_running || self.video_is_running || self.is_summarizing() || self.models_move.is_some();
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal(|ui| {
                let field = ui.add(egui::TextEdit::singleline(&mut self.models_edit).desired_width(420.0));
                name_control(&field, "Carpeta de los modelos");
                if field.lost_focus() {
                    self.set_models_dir(&self.models_edit.clone());
                }
                if ui.button("📂 Elegir carpeta").clicked() && let Some(dir) = (self.pick_folder)() {
                    self.set_models_dir(&dir.to_string_lossy());
                }
                if self.settings.models_dir.is_some() && ui.button("Usar la de por defecto").clicked() {
                    self.set_models_dir("");
                }
            });
            if let Some(old) = self.old_models_dir.clone() {
                let gb = models::downloaded(&old).iter().map(|f| f.1).sum::<u64>() as f64 / 1e9;
                ui.label(format!("En la carpeta anterior ({}) quedan {gb:.1} GB de modelos.", old.display()));
                if ui.button("Moverlos a la carpeta nueva").clicked() {
                    self.start_models_move(old);
                }
            }
        });
        let gb = models::downloaded(&self.env.models_dir()).iter().map(|f| f.1).sum::<u64>() as f64 / 1e9;
        Self::hint(ui, &format!("Aquí se guardan y se buscan todos los modelos. Ahora ocupan {gb:.1} GB."));
        if !self.models_status.is_empty() {
            ui.label(&self.models_status);
        }
    }

    fn poll_voices(&mut self) {
        let unlocked = self.voice_memory.poll(self.is_running || self.video_is_running);
        if unlocked {
            self.name_speakers();
            self.remember_voices();
        }
    }

    fn name_speakers(&mut self) {
        if self.settings.voice_memory {
            self.voice_memory.name_speakers(&self.rt_heard, &mut self.rt_speakers);
            self.voice_memory.name_speakers(&self.video_heard, &mut self.video_speakers);
        }
    }

    /// Guarda las voces con nombre de las transcripciones terminadas.
    fn remember_voices(&mut self) {
        if !self.settings.voice_memory {
            return;
        }
        if !self.is_running {
            self.voice_memory.remember(&mut self.rt_heard, &self.rt_speakers);
        }
        if !self.video_is_running {
            self.voice_memory.remember(&mut self.video_heard, &self.video_speakers);
        }
    }

    /// Al empezar a transcribir: pide la contraseña si hay que reconocer voces.
    fn prepare_voices(&mut self) {
        let wanted = self.settings.voice_memory && self.diarize_config.enabled;
        if wanted && self.voice_memory.voices.is_none() && !self.voice_memory.is_busy() {
            self.voice_memory.unlock();
        }
    }

    // ── Resúmenes ─────────────────────────────────────────────────────────

    fn is_summarizing(&self) -> bool {
        !self.old_summaries.is_empty()
            || [&self.rt_summary, &self.video_summary, &self.llm_download].iter().any(|s| s.job.is_some())
    }

    fn poll_summaries(&mut self) {
        if self.rt_summary.job.is_some() && self.is_running {
            let lines = self.live_summary_lines();
            self.rt_summary.feed(&lines, false);
        }
        if self.video_summary.job.is_some() && self.video_is_running {
            let lines = self.video_summary_lines();
            self.video_summary.feed(&lines, false);
        }
        self.rt_summary.poll(&self.rt_speakers);
        self.video_summary.poll(&self.video_speakers);
        self.llm_download.poll(&[]);
        for (summary, speakers) in &mut self.old_summaries {
            summary.poll(speakers);
        }
        self.old_summaries.retain(|(s, _)| s.job.is_some());
    }

    fn new_summary_job(&self) -> SummaryJob {
        SummaryJob::start(
            self.env.data_dir(), self.env.models_dir(), llm::model(&self.settings.summary_model), self.settings.summary_timing,
            summary::language(&self.lang_config), &TURNS,
        )
    }

    /// Aparta el resumen de la sesión en vivo o del vídeo antes de empezar otra: sigue su
    /// curso hasta añadirse a su minuta.
    fn retire_summary(&mut self, video: bool) {
        let (summary, speakers) = if video {
            (&mut self.video_summary, &self.video_speakers)
        } else {
            (&mut self.rt_summary, &self.rt_speakers)
        };
        let old = std::mem::take(summary);
        if old.job.is_some() {
            self.old_summaries.push((old, speakers.clone()));
        }
    }

    /// En paralelo, el resumen empieza a la vez que la transcripción.
    fn start_parallel_summary(&mut self, video: bool) {
        if self.settings.summary_timing == SummaryTiming::Parallel {
            self.start_summary(video);
        }
    }

    fn start_summary(&mut self, video: bool) {
        let summary = if video { &self.video_summary } else { &self.rt_summary };
        if !self.settings.summary || !llm::is_supported() || summary.job.is_some() {
            return;
        }
        let summary = Summary { job: Some(self.new_summary_job()), ..Default::default() };
        *if video { &mut self.video_summary } else { &mut self.rt_summary } = summary;
    }

    fn live_summary_lines(&self) -> Vec<String> {
        self.live_lines.iter()
            .map(|l| format!("{}: {}", anonymous(l.speaker_id, l.also).unwrap_or_else(|| l.name.clone()), l.text))
            .collect()
    }

    fn video_summary_lines(&self) -> Vec<String> {
        self.video_segments.iter()
            .map(|s| anonymous(s.speaker_id, s.also).map_or(s.text.clone(), |who| format!("{who}: {}", s.text)))
            .collect()
    }

    fn summary_ui(ui: &mut egui::Ui, summary: &Summary, speakers: &[SpeakerInfo]) {
        if !summary.status.is_empty() {
            ui.label(&summary.status);
        }
        if !summary.text.is_empty() {
            egui::CollapsingHeader::new("📝 Resumen automático (revísalo: puede contener errores)")
                .default_open(true)
                .show(ui, |ui| {
                    let text = summary::with_names(&summary.text, speakers);
                    egui::ScrollArea::vertical().id_salt("summary").max_height(220.0).show(ui, |ui| ui.label(&text));
                    if ui.button("📋 Copiar resumen").clicked() {
                        ui.ctx().copy_text(text);
                    }
                });
        }
    }

    // ── Helpers de speakers ───────────────────────────────────────────────

    fn ensure_rt_speaker(&mut self, id: usize) {
        while self.rt_speakers.len() <= id {
            self.rt_speakers.push(SpeakerInfo::new(self.rt_speakers.len()));
        }
    }

    fn ensure_video_speaker(&mut self, id: usize) {
        while self.video_speakers.len() <= id {
            self.video_speakers.push(SpeakerInfo::new(self.video_speakers.len()));
        }
    }

    fn speaker_color_egui(color: (u8, u8, u8)) -> egui::Color32 {
        egui::Color32::from_rgb(color.0, color.1, color.2)
    }

    // ── Pestaña: Transcripción en tiempo real ──────────────────────────────

    fn open_loopback_setup(&mut self) {
        self.loopback_info = Some(check_loopback_status());
        self.show_loopback_setup = true;
    }

    fn start_audio_capture(&mut self) {
        let active: Vec<InterlocutorProfile> = self.interlocutors
            .iter().filter(|p| p.is_active).cloned().collect();

        if active.is_empty() {
            self.status_message = "❌ Debe añadir y activar al menos una fuente.".into();
            return;
        }

        if let Some(problem) = self.models_problem() {
            self.status_message = problem;
            return;
        }

        let (tx, rx) = channel::<AudioMessage>();
        self.ui_rx = Some(rx);

        let stop = Arc::new(AtomicBool::new(false));
        self.stop_signal = Some(stop.clone());

        let model = self.model_name.clone();
        let models_dir = self.env.models_dir();
        let n = active.len();
        let lang = self.lang_config.clone();
        let diarize = self.diarize_config.clone();

        self.retire_summary(false);
        self.start_parallel_summary(false);
        self.rt_speakers.clear();
        self.rt_heard = HeardVoices::default();
        self.prepare_voices();

        thread::spawn(move || {
            if let Err(e) = audio_thread_main(&models_dir, &model, tx.clone(), stop, active, lang, diarize) {
                let _ = tx.send(AudioMessage::Error(format!("{:#}", e)));
                let _ = tx.send(AudioMessage::Finished);
            }
        });

        self.is_running = true;
        self.is_stopping = false;
        self.live_lines.clear();
        self.status_message = format!("Iniciando {} fuentes de audio...", n);
    }

    /// Deja de grabar. Lo ya grabado se termina de transcribir en segundo plano
    /// y la minuta se guarda al recibir `Finished`.
    fn stop_audio_capture(&mut self) {
        if let Some(signal) = self.stop_signal.take() {
            signal.store(true, Ordering::SeqCst);
        }
        self.is_stopping = true;
        self.status_message = "⏳ Transcribiendo las últimas palabras...".into();
    }

    fn finish_capture(&mut self) {
        // Al soltar el receptor, el trabajo que quede se cancela.
        self.ui_rx = None;
        self.stop_signal = None;
        self.is_running = false;
        self.is_stopping = false;
        if self.live_lines.is_empty() {
            self.rt_summary = Summary::default();
            // Conservar el error que explica por qué no hay texto.
            if !self.status_message.starts_with('❌') {
                self.status_message = "Captura detenida. No se ha detectado voz.".into();
            }
            return;
        }
        self.remember_voices();
        self.start_summary(false);
        let lines = self.live_summary_lines();
        self.rt_summary.feed(&lines, true);
        let failure = Some(&self.status_message).filter(|s| s.starts_with('❌')).map(|s| format!(" {s}"));
        self.status_message = match self.save_transcript() {
            Ok(path) => {
                let message = format!(
                    "✅ Captura detenida. Minuta guardada en: {}{}", path.display(), failure.unwrap_or_default()
                );
                self.rt_summary.minute = Some(path);
                message
            }
            Err(e) => format!("⚠ Captura detenida. Error al guardar minuta: {e:?}"),
        };
    }

    fn model_combo(&mut self, ui: &mut egui::Ui, id: &str) {
        let combo = egui::ComboBox::from_id_salt(id)
            .selected_text(&self.model_name)
            .width(180.0)
            .show_ui(ui, |ui| {
                for (name, label) in WHISPER_MODELS {
                    ui.selectable_value(&mut self.model_name, name.into(), label);
                }
            });
        name_control(&combo.response, "Modelo Whisper");
    }

    /// Nombres de los hablantes detectados, editables. Devuelve si se acaba de editar alguno.
    fn speaker_editor(ui: &mut egui::Ui, speakers: &mut [SpeakerInfo]) -> bool {
        let mut edited = false;
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Hablantes:").strong());
            for sp in speakers {
                ui.colored_label(Self::speaker_color_egui(sp.color), "⚫");
                let field = ui.add(
                    egui::TextEdit::singleline(&mut sp.label)
                        .desired_width(100.0)
                        .hint_text(format!("Speaker {}", sp.id + 1)),
                );
                name_control(&field, &format!("Nombre del hablante {}", sp.id + 1));
                if field.changed() {
                    sp.recognized = false;
                }
                edited |= field.lost_focus();
                if sp.recognized {
                    ui.label("🔓").on_hover_text("Voz reconocida por su huella. Corrige el nombre si no es quien dice.");
                }
                ui.add_space(8.0);
            }
        });
        edited
    }

    fn transcriber_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("🎤 Transcripción en Tiempo Real");
        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Modelo Whisper:");
            ui.add_enabled_ui(!self.is_running, |ui| self.model_combo(ui, "live_model"));
        });

        ui.add_space(10.0);

        let label = match (self.is_running, self.is_stopping) {
            (_, true) => "⏭ Guardar sin esperar",
            (true, _) => "⏹ Detener Captura",
            _ => "▶ Iniciar Captura",
        };
        let enabled = self.is_running || !self.interlocutors.is_empty();
        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
            if self.is_stopping {
                self.finish_capture();
            } else if self.is_running {
                self.stop_audio_capture();
            } else {
                self.start_audio_capture();
            }
        }

        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Estado:");
            ui.colored_label(
                if self.is_running { egui::Color32::GREEN } else { egui::Color32::GRAY },
                &self.status_message,
            );
        });

        if !self.rt_speakers.is_empty() && Self::speaker_editor(ui, &mut self.rt_speakers) {
            self.remember_voices();
        }
        self.voice_status_ui(ui);
        Self::summary_ui(ui, &self.rt_summary, &self.rt_speakers);

        ui.add_space(10.0);
        ui.label("📝 Minuta (Interlocutor) Texto:");

        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .max_height(text_area_height(ui))
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for line in &self.live_lines {
                    ui.horizontal_wrapped(|ui| {
                        let speaker = line.speaker_id.and_then(|s| self.rt_speakers.get(s));
                        let color = speaker.map_or(egui::Color32::GRAY, |s| Self::speaker_color_egui(s.color));
                        ui.colored_label(color, format!("({})", self.line_author(line)));
                        ui.label(&line.text);
                    });
                }
            });

        if ui.button("🗑 Limpiar").clicked() {
            if self.is_running {
                self.rt_summary.sent = 0;
            } else {
                self.retire_summary(false);
            }
            self.live_lines.clear();
        }
    }

    // ── Pestaña: Transcripción de vídeo ────────────────────────────────────

    fn video_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("🎬 Transcripción de Vídeo / Audio");
        ui.separator();

        // Selector de archivo
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!self.video_is_running, |ui| {
                if ui.button("📂 Seleccionar archivo").clicked()
                    && let Some(path) = (self.pick_file)()
                    {
                        self.video_file_path = Some(path.to_string_lossy().to_string());
                        self.retire_summary(true);
                        self.video_segments.clear();
                        self.video_speakers.clear();
                        self.video_timeline.clear();
                        self.video_progress = 0.0;
                        self.video_total_duration = 0.0;
                        self.video_status = "Archivo seleccionado. Listo para transcribir.".into();
                    }
            });

            match &self.video_file_path {
                Some(p) => {
                    let name = Path::new(p)
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| p.clone());
                    ui.label(egui::RichText::new(&name).strong());
                }
                None => { ui.label(egui::RichText::new("Sin archivo seleccionado").weak()); }
            }
        });

        ui.add_space(6.0);

        // Modelo + botón de inicio/parada
        ui.horizontal(|ui| {
            ui.label("Modelo:");
            ui.add_enabled_ui(!self.video_is_running, |ui| {
                self.model_combo(ui, "video_model");
            });

            ui.add_space(10.0);

            let can_start = self.video_file_path.is_some() && !self.video_is_running;

            if self.video_is_running {
                if ui.button("⏹ Cancelar").clicked() {
                    if let Some(sig) = self.video_stop_signal.take() {
                        sig.store(true, Ordering::SeqCst);
                    }
                    // Actualizar estado inmediatamente en la UI, sin esperar al hilo
                    self.video_rx = None;
                    self.video_summary = Summary::default();
                    self.video_is_running = false;
                    self.video_progress = 0.0;
                    self.video_status = "⛔ Cancelado por el usuario.".into();
                }
            } else if ui.add_enabled(can_start, egui::Button::new("▶ Transcribir")).clicked() {
                self.start_video_transcription();
            }
        });

        ui.add_space(6.0);

        // Barra de progreso
        if self.video_is_running || self.video_progress > 0.0 {
            let bar = egui::ProgressBar::new(self.video_progress)
                .show_percentage()
                .animate(self.video_is_running);
            ui.add(bar);
        }

        // ── Timeline de diarización ───────────────────────────────────────
        if !self.video_timeline.is_empty() {
            ui.add_space(4.0);
            self.draw_speaker_timeline(ui);
        }

        // Estado
        ui.horizontal(|ui| {
            ui.label("Estado:");
            ui.colored_label(
                if self.video_is_running { egui::Color32::GREEN } else { egui::Color32::GRAY },
                &self.video_status,
            );
        });

        // Estado de diarización (persiste aunque Whisper sobreescriba el status principal)
        if !self.video_diarize_warning.is_empty() {
            let color = if self.video_diarize_warning.starts_with('✅') {
                egui::Color32::from_rgb(52, 168, 83)  // verde
            } else {
                egui::Color32::YELLOW
            };
            ui.colored_label(color, &self.video_diarize_warning);
        }

        // ── Speaker labels editables ──────────────────────────────────────
        if !self.video_speakers.is_empty() && !self.video_is_running
            && Self::speaker_editor(ui, &mut self.video_speakers)
        {
            self.remember_voices();
        }
        self.voice_status_ui(ui);
        Self::summary_ui(ui, &self.video_summary, &self.video_speakers);

        ui.separator();

        // Transcripción
        ui.label("📝 Transcripción [HH:MM:SS] (Speaker) texto:");

        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .max_height(text_area_height(ui))
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for seg in &self.video_segments {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new(format!("[{}]", seg.timestamp))
                                .monospace()
                                .color(egui::Color32::GRAY),
                        );

                        if let Some(sid) = seg.speaker_id
                            && sid < self.video_speakers.len() {
                                let sp = &self.video_speakers[sid];
                                let color = Self::speaker_color_egui(sp.color);
                                let names = speaker_names(&self.video_speakers, Some(sid), seg.also).unwrap_or_default();
                                ui.colored_label(color, format!("({names})"));
                            }

                        ui.label(&seg.text);
                    });
                }
            });

        ui.horizontal(|ui| {
            if ui.button("🗑 Limpiar").clicked() {
                if self.video_is_running {
                    self.video_summary.sent = 0;
                } else {
                    self.retire_summary(true);
                }
                self.video_heard = HeardVoices::default();
                self.video_segments.clear();
                self.video_speakers.clear();
                self.video_timeline.clear();
                self.video_progress = 0.0;
                self.video_total_duration = 0.0;
            }
            if !self.video_segments.is_empty() && !self.video_is_running
                && ui.button("💾 Guardar").clicked() {
                    match self.save_video_transcript() {
                        Ok(p) => self.video_status = format!("✅ Guardado en: {}", p.display()),
                        Err(e) => self.video_status = format!("❌ Error al guardar: {:?}", e),
                    }
                }
        });
    }

    /// Dibuja la timeline visual de diarización (barra horizontal con colores por speaker).
    fn draw_speaker_timeline(&self, ui: &mut egui::Ui) {
        let available_width = ui.available_width();
        let height = 22.0;

        let (rect, _response) = ui.allocate_exact_size(
            egui::vec2(available_width, height),
            egui::Sense::hover(),
        );

        if self.video_total_duration <= 0.0 { return; }

        let painter = ui.painter_at(rect);

        // Fondo
        painter.rect_filled(rect, 3.0, egui::Color32::from_gray(50));

        // Segmentos coloreados por speaker
        for entry in &self.video_timeline {
            let x_start = rect.left()
                + (entry.start_secs / self.video_total_duration) as f32 * rect.width();
            let x_end = rect.left()
                + (entry.end_secs / self.video_total_duration) as f32 * rect.width();

            let color = if entry.speaker_id < self.video_speakers.len() {
                let c = self.video_speakers[entry.speaker_id].color;
                egui::Color32::from_rgba_premultiplied(c.0, c.1, c.2, 200)
            } else {
                let c = SPEAKER_COLORS[entry.speaker_id % SPEAKER_COLORS.len()];
                egui::Color32::from_rgba_premultiplied(c.0, c.1, c.2, 200)
            };

            let seg_rect = egui::Rect::from_min_max(
                egui::pos2(x_start, rect.top() + 1.0),
                egui::pos2(x_end, rect.bottom() - 1.0),
            );
            painter.rect_filled(seg_rect, 1.0, color);
        }

        // Borde
        painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0_f32, egui::Color32::from_gray(80)), egui::StrokeKind::Outside);
    }

    fn start_video_transcription(&mut self) {
        let file_path = match &self.video_file_path {
            Some(p) => p.clone(),
            None => return,
        };

        if let Some(problem) = self.models_problem() {
            self.video_status = problem;
            return;
        }

        let (tx, rx) = channel::<VideoMessage>();
        self.video_rx = Some(rx);

        let stop = Arc::new(AtomicBool::new(false));
        self.video_stop_signal = Some(stop.clone());

        let model = self.model_name.clone();
        let lang = self.lang_config.clone();
        let diarize = self.diarize_config.clone();
        let env = self.env.clone();

        thread::spawn(move || {
            let file = Path::new(&file_path);
            if let Err(e) = video_transcription_thread(&env, file, &model, lang, diarize, tx.clone(), stop) {
                let _ = tx.send(VideoMessage::Error(format!("{:#}", e)));
            }
        });

        self.retire_summary(true);
        self.start_parallel_summary(true);
        self.video_heard = HeardVoices::default();
        self.prepare_voices();
        self.video_is_running = true;
        self.video_segments.clear();
        self.video_speakers.clear();
        self.video_timeline.clear();
        self.video_progress = 0.0;
        self.video_total_duration = 0.0;
        self.video_diarize_warning.clear();
        self.video_status = "Iniciando...".into();
    }

    fn save_video_transcript(&self) -> Result<PathBuf> {
        if self.video_segments.is_empty() {
            return Err(anyhow!("No hay transcripción para guardar."));
        }

        let stem = self.video_file_path
            .as_deref()
            .and_then(|p| Path::new(p).file_stem())
            .map(|s| s.to_string_lossy().replace(' ', "_"))
            .unwrap_or_else(|| "video".into());

        let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
        let filename = format!("{}_{}.md", stem, timestamp);
        let output_path = Path::new(&self.output_dir).join(filename);

        std::fs::create_dir_all(&self.output_dir)?;

        let mut content = format!(
            "# Transcripción: {}\n\nFecha: {}\n",
            stem,
            Local::now().format("%d-%m-%Y %H:%M:%S"),
        );

        // Leyenda de speakers
        if !self.video_speakers.is_empty() {
            content.push_str("\n## Hablantes\n\n");
            for sp in &self.video_speakers {
                content.push_str(&format!("- **{}** (Speaker {})\n", sp.label, sp.id + 1));
            }
        }

        content.push_str("\n---\n\n");

        for seg in &self.video_segments {
            let speaker_label = speaker_names(&self.video_speakers, seg.speaker_id, seg.also)
                .map(|names| format!(" ({names})"))
                .unwrap_or_default();

            content.push_str(&format!("[{}]{} {}\n", seg.timestamp, speaker_label, seg.text));
        }
        if !self.video_summary.text.is_empty() {
            content.push_str(&summary::section(&self.video_summary.text, &self.video_speakers));
        }

        std::fs::write(&output_path, content)?;
        Ok(output_path)
    }

    // ── Pestaña: Configuración ─────────────────────────────────────────────

    fn save_settings(&mut self) {
        if let Err(e) = self.settings.save(&self.env.data_dir()) {
            self.status_message = format!("❌ No se pudieron guardar los ajustes: {e:#}");
        }
    }

    /// Estado del recuerdo de voces en las pestañas de transcripción.
    fn voice_status_ui(&mut self, ui: &mut egui::Ui) {
        if !self.settings.voice_memory || !self.diarize_config.enabled {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            if self.voice_memory.voices.is_none() && !self.voice_memory.is_busy()
                && ui.button("🔑 Desbloquear huellas de voz").clicked()
            {
                self.voice_memory.unlock();
            }
            ui.label(&self.voice_memory.status);
        });
    }

    fn hint(ui: &mut egui::Ui, text: &str) {
        ui.label(egui::RichText::new(text).small().color(egui::Color32::GRAY));
    }

    fn voice_settings_ui(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("🔒 Recuerdo de voces").strong());
        ui.add_space(4.0);
        if ui.checkbox(&mut self.settings.voice_memory, "Recordar las voces a las que ponga nombre").changed() {
            if !self.settings.voice_memory {
                self.voice_memory.lock();
            }
            self.save_settings();
        }
        Self::hint(ui,
            "Reconoce en próximas reuniones a quien hayas puesto nombre. Necesita la diferenciación de voces.\n\
             Guarda una huella numérica, nunca audio, cifrada y accesible solo con la contraseña de este equipo.\n\
             Es un dato biométrico: informa a las personas y pide su consentimiento antes de activarlo.");
        ui.horizontal(|ui| {
            let label = ui.label("Borrar una huella si no se vuelve a oír esa voz en");
            let days = ui.add(egui::Slider::new(&mut self.settings.voice_days, 1..=MAX_VOICE_DAYS).suffix(" días"))
                .labelled_by(label.id);
            if days.drag_stopped() || (days.changed() && !days.dragged()) {
                self.voice_memory.set_days(self.settings.voice_days);
                self.save_settings();
            }
        });

        ui.add_enabled_ui(!self.voice_memory.is_busy(), |ui| {
            ui.horizontal(|ui| {
                let field = ui.add(
                    egui::TextEdit::singleline(&mut self.voice_memory.query)
                        .desired_width(160.0)
                        .hint_text("Nombre"),
                );
                name_control(&field, "Nombre de la voz");
                let label = if self.voice_memory.query.trim().is_empty() {
                    "Borrar todas las huellas de voz"
                } else {
                    "Eliminar esta huella de voz"
                };
                if ui.button(label).clicked() {
                    self.voice_memory.delete();
                }
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("Huellas guardadas: {}", self.voice_memory.count));
            if self.voice_memory.voices.is_some() {
                if ui.button("🔒 Bloquear").clicked() {
                    self.voice_memory.lock();
                }
            } else if self.voice_memory.count > 0
                && ui.add_enabled(!self.voice_memory.is_busy(), egui::Button::new("🔑 Ver nombres")).clicked()
            {
                self.voice_memory.unlock();
            }
            for v in self.voice_memory.voices.iter().flatten() {
                ui.label(format!("• {} ({} d)", v.name, v.days_left(unix_now(), self.settings.voice_days)));
            }
        });
        ui.label(&self.voice_memory.status);
    }

    fn summary_settings_ui(&mut self, ui: &mut egui::Ui, supported: bool) {
        ui.label(egui::RichText::new("📝 Resumen con acuerdos y tareas").strong());
        ui.add_space(4.0);
        if !supported {
            ui.label("No disponible en este tipo de equipo.");
            return;
        }
        let before = self.settings.clone();
        ui.checkbox(&mut self.settings.summary, "Añadir un resumen automático al final de la minuta");
        let model = llm::model(&self.settings.summary_model);
        ui.horizontal(|ui| {
            ui.label("Modelo:");
            let combo = egui::ComboBox::from_id_salt("llm").selected_text(model.label).width(240.0).show_ui(ui, |ui| {
                for m in &llm::MODELS {
                    ui.selectable_value(&mut self.settings.summary_model, m.id.into(), m.label);
                }
            });
            name_control(&combo.response, "Modelo de resumen");
        });
        let model = llm::model(&self.settings.summary_model);
        let downloaded = llm::is_downloaded(&self.env.data_dir(), &self.env.models_dir(), model);
        ui.label(format!(
            "💾 {}: ocupa {:.1} GB de disco y usa unos {:.1} GB de RAM mientras redacta. \
             Funciona en este equipo: el texto no sale de él.",
            if downloaded { "Ya descargado en local" } else { "Es una descarga en local" }, model.disk_gb, model.ram_gb,
        ));
        ui.radio_value(
            &mut self.settings.summary_timing, SummaryTiming::Parallel,
            format!("En paralelo: resume mientras transcribe (suma sus {:.1} GB a la RAM de Whisper)", model.ram_gb),
        );
        ui.radio_value(
            &mut self.settings.summary_timing, SummaryTiming::Serial,
            "En serie: espera a terminar y a liberar la RAM de Whisper (para equipos justos de memoria)",
        );
        if self.llm_download.job.is_some() {
            if ui.button("Cancelar descarga").clicked() {
                self.llm_download = Summary::default();
            }
        } else if !downloaded && ui.button("📥 Descargar ahora").clicked() {
            if let Some(problem) = self.models_problem() {
                self.llm_download.status = problem;
                return;
            }
            let mut job = self.new_summary_job();
            job.finish();
            self.llm_download.job = Some(job);
        }
        if !self.llm_download.status.is_empty() {
            let done = downloaded && self.llm_download.job.is_none();
            ui.label(if done { "✅ Modelo listo" } else { &self.llm_download.status });
        }
        if self.settings != before {
            self.save_settings();
        }
    }

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().id_salt("settings").show(ui, |ui| self.settings_content(ui));
    }

    fn settings_content(&mut self, ui: &mut egui::Ui) {
        ui.heading("⚙ Configuración de Interlocutores y Audio");
        ui.separator();

        // ── Idioma ────────────────────────────────────────────────────────
        ui.label(egui::RichText::new("🌐 Idioma").strong());
        ui.add_space(4.0);

        ui.add_enabled_ui(!self.is_running, |ui| {
            ui.horizontal(|ui| {
                ui.label("Idioma original:");
                let combo = egui::ComboBox::from_id_salt("lang_source")
                    .selected_text(self.lang_config.source_label())
                    .width(160.0)
                    .show_ui(ui, |ui| {
                        for (label, code) in SOURCE_LANGUAGES {
                            ui.selectable_value(&mut self.lang_config.source_lang, *code, *label);
                        }
                    });
                name_control(&combo.response, "Idioma original");

                ui.add_space(16.0);

                ui.label("Idioma destino:");
                let combo = egui::ComboBox::from_id_salt("lang_dest")
                    .selected_text(self.lang_config.dest_label())
                    .width(200.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.lang_config.translate_to_english,
                            false,
                            "Original (sin traducción)",
                        );
                        ui.selectable_value(
                            &mut self.lang_config.translate_to_english,
                            true,
                            "English (traducir)",
                        );
                    });
                name_control(&combo.response, "Idioma destino");
            });

            ui.label(
                egui::RichText::new("ℹ Whisper solo puede traducir al inglés de forma nativa.")
                    .small()
                    .color(egui::Color32::GRAY),
            );
        });

        ui.add_space(10.0);
        ui.separator();

        // ── Diarización ───────────────────────────────────────────────────
        ui.label(egui::RichText::new("🔊 Diarización de Hablantes").strong());
        ui.add_space(4.0);

        ui.add_enabled_ui(!self.is_running && !self.video_is_running, |ui| {
            ui.checkbox(&mut self.diarize_config.enabled, "Activar diferenciación de voces");

            if self.diarize_config.enabled {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Modo:");
                    ui.radio_value(&mut self.diarize_config.mode, DiarizeMode::Auto, "Auto-detección");
                    ui.radio_value(&mut self.diarize_config.mode, DiarizeMode::Manual, "Nº manual");
                });

                match self.diarize_config.mode {
                    DiarizeMode::Auto => {
                        ui.horizontal(|ui| {
                            ui.label("Sensibilidad:");
                            ui.add(
                                egui::Slider::new(&mut self.diarize_config.threshold, 0.20..=0.60)
                                    .text("umbral de parecido")
                                    .step_by(0.05),
                            );
                        });
                        ui.label(
                            egui::RichText::new(
                                "ℹ Más alto = distingue más (puede separar a una misma persona).\n\
                                 Más bajo = junta voces parecidas. Recomendado: 0.35.\n\
                                 Si sabes cuántas personas hablan, usa «Nº manual»: es más fiable."
                            )
                            .small()
                            .color(egui::Color32::GRAY),
                        );
                    }
                    DiarizeMode::Manual => {
                        ui.horizontal(|ui| {
                            let label = ui.label("Nº de hablantes:");
                            ui.add(
                                egui::DragValue::new(&mut self.diarize_config.num_speakers)
                                    .range(2..=10)
                                    .speed(0.1),
                            )
                            .labelled_by(label.id);
                        });
                    }
                }

                ui.add_space(4.0);
                ui.label(
                    egui::RichText::new(
                        "Requiere un modelo de voces (~115 MB) que se descarga la primera vez.\n\
                         En vivo, los hablantes se van corrigiendo a medida que se oye más audio."
                    )
                    .small()
                    .color(egui::Color32::GRAY),
                );
            }
        });

        ui.add_space(10.0);
        ui.separator();

        self.voice_settings_ui(ui);
        ui.add_space(10.0);
        ui.separator();

        ui.add_enabled_ui(!self.is_running && !self.video_is_running, |ui| self.summary_settings_ui(ui, llm::is_supported()));
        ui.add_space(10.0);
        ui.separator();

        self.models_settings_ui(ui);
        ui.add_space(10.0);
        ui.separator();

        // ── Loopback ──────────────────────────────────────────────────────
        ui.horizontal(|ui| {
            if ui.button("📊 Configurar Captura de Salida").clicked() {
                self.open_loopback_setup();
            }
            let n = self.all_output_devices.len();
            if n > 0 {
                ui.colored_label(egui::Color32::GREEN, format!("✅ {} dispositivos loopback", n));
            } else {
                ui.colored_label(egui::Color32::YELLOW, "⚠ Sin dispositivos de salida");
            }
        });

        ui.add_space(10.0);

        // ── Interlocutores ────────────────────────────────────────────────
        ui.add_enabled_ui(!self.is_running, |ui| {
            ui.label("Añadir nueva fuente de audio:");
            ui.horizontal(|ui| {
                if ui.button("➕ Entrada (Micrófono)").clicked() {
                    self.add_new_profile(SourceType::Input);
                }
                if ui.button("➕ Salida (Loopback)").clicked() {
                    if self.all_output_devices.is_empty() {
                        self.status_message = "⚠ Configure dispositivos loopback primero".into();
                        self.open_loopback_setup();
                    } else {
                        self.add_new_profile(SourceType::Output);
                    }
                }
            });
        });

        ui.add_space(10.0);
        ui.label("Perfiles Activos:");

        let input_devices = &self.all_input_devices;
        let output_devices = &self.all_output_devices;
        let mut to_remove: Option<usize> = None;

        ui.vertical(|ui| {
            for (idx, profile) in self.interlocutors.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    let active = ui.checkbox(&mut profile.is_active, "");
                    name_control(&active, &format!("Usar el interlocutor {}", profile.id));

                    let (devices_to_show, icon) = match profile.source_type {
                        SourceType::Input => (input_devices, "🎤"),
                        SourceType::Output => (output_devices, "📊"),
                    };
                    ui.label(icon);

                    let device_name = Self::get_device_name_static(
                        input_devices,
                        output_devices,
                        profile.source_type.clone(),
                        profile.device_id,
                    );

                    let combo = egui::ComboBox::from_id_salt(profile.id)
                        .selected_text(device_name)
                        .width(220.0)
                        .show_ui(ui, |ui| {
                            for device in devices_to_show {
                                let r = ui.selectable_value(
                                    &mut profile.device_id,
                                    device.id,
                                    &device.name,
                                );
                                if r.clicked() {
                                    profile.technical_name = device.technical_name.clone();
                                }
                            }
                        });
                    name_control(&combo.response, &format!("Dispositivo del interlocutor {}", profile.id));

                    let field = ui.add(
                        egui::TextEdit::singleline(&mut profile.name)
                            .desired_width(130.0)
                            .hint_text(format!("Interlocutor {}", profile.id)),
                    );
                    name_control(&field, &format!("Nombre del interlocutor {}", profile.id));

                    if ui.button("🗑").clicked() {
                        to_remove = Some(idx);
                    }
                });
            }
        });

        if let Some(idx) = to_remove {
            self.remove_profile(idx);
        }

        if self.is_running {
            ui.label(
                egui::RichText::new("⚠ Detenga la captura para cambiar la configuración.")
                    .color(egui::Color32::YELLOW),
            );
        }

        ui.separator();
        let label = ui.label("Ruta de guardado de minutas (Markdown):");
        ui.add_enabled(
            !self.is_running,
            egui::TextEdit::singleline(&mut self.output_dir).desired_width(300.0),
        )
        .labelled_by(label.id);
    }

    fn show_loopback_dialog(&mut self, ctx: &egui::Context) {
        let mut close = false;
        let mut refreshed = None;

        egui::Window::new("📊 Configuración de Captura de Audio de Salida")
            .collapsible(false)
            .resizable(true)
            .default_width(650.0)
            .show(ctx, |ui| {
                if let Some(info) = &self.loopback_info {
                    ui.label(egui::RichText::new(&info.message).size(16.0).strong());
                    ui.add_space(10.0);

                    match info.status {
                        LoopbackStatus::Available => {
                            ui.colored_label(egui::Color32::GREEN, "✅ Sistema configurado correctamente");
                            for dev in &info.loopback_devices {
                                ui.label(format!("  • {}", dev.name));
                            }
                        }
                        _ => {
                            ui.label("Instrucciones:");
                            ui.separator();
                            egui::ScrollArea::vertical().max_height(250.0).show(ui, |ui| {
                                for line in &info.instructions {
                                    if line.is_empty() {
                                        ui.add_space(5.0);
                                    } else {
                                        ui.label(line);
                                    }
                                }
                            });
                        }
                    }

                    ui.add_space(10.0);
                    ui.separator();
                    ui.horizontal(|ui| {
                        if ui.button("🔄 Actualizar Dispositivos").clicked() {
                            refreshed = Some((capture::input_devices(), capture::output_devices()));
                        }
                        if ui.button("Cerrar").clicked() { close = true; }
                    });
                }
            });

        if close {
            self.show_loopback_setup = false;
        }
        if let Some((inputs, outputs)) = refreshed {
            self.set_devices(inputs, outputs);
        }
    }

    fn set_devices(&mut self, inputs: Vec<DeviceInfo>, outputs: Vec<DeviceInfo>) {
        self.show_loopback_setup = outputs.is_empty();
        self.status_message = if outputs.is_empty() {
            "⚠ No se detectaron dispositivos loopback".into()
        } else {
            format!("✅ {} dispositivos loopback detectados", outputs.len())
        };
        self.all_input_devices = inputs;
        self.all_output_devices = outputs;
    }

    // ── Helpers ────────────────────────────────────────────────────────────

    fn add_new_profile(&mut self, source_type: SourceType) {
        let raw = match source_type {
            SourceType::Input => &self.all_input_devices,
            SourceType::Output => &self.all_output_devices,
        };
        let device_id = raw.first().map(|d| d.id).unwrap_or(0);
        let new_id = self.interlocutors.iter().map(|p| p.id + 1).max().unwrap_or(0);
        self.interlocutors.push(InterlocutorProfile {
            id: new_id,
            device_id,
            source_type,
            name: format!("Interlocutor {}", new_id),
            is_active: true,
            technical_name: raw.first().and_then(|d| d.technical_name.clone()),
        });
    }

    fn remove_profile(&mut self, index: usize) {
        if index < self.interlocutors.len() {
            self.interlocutors.remove(index);
        }
    }

    /// «Interlocutor/Hablante» de una línea en vivo.
    fn line_author(&self, line: &LiveLine) -> String {
        match speaker_names(&self.rt_speakers, line.speaker_id, line.also) {
            Some(names) => format!("{}/{names}", line.name),
            None => line.name.clone(),
        }
    }

    fn save_transcript(&self) -> Result<PathBuf> {
        let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
        let names: String = self.interlocutors.iter()
            .filter(|p| p.is_active)
            .map(|p| p.name.replace(' ', "_"))
            .collect::<Vec<_>>()
            .join("_");
        let output_path = Path::new(&self.output_dir).join(format!("{}_{}.md", names, timestamp));
        std::fs::create_dir_all(&self.output_dir)?;

        let mut content = format!(
            "# Minuta de Transcripción\n\nFecha: {}\n",
            Local::now().format("%d-%m-%Y %H:%M:%S"),
        );

        // Leyenda de speakers (real-time)
        if !self.rt_speakers.is_empty() {
            content.push_str("\n## Hablantes detectados\n\n");
            for sp in &self.rt_speakers {
                content.push_str(&format!("- **{}**\n", sp.label));
            }
        }

        content.push_str("\n---\n\n");
        for line in &self.live_lines {
            content.push_str(&format!("({}) {}\n", self.line_author(line), line.text));
        }

        std::fs::write(&output_path, content)?;
        Ok(output_path)
    }

    fn get_device_name_static(
        inputs: &[DeviceInfo], outputs: &[DeviceInfo],
        source_type: SourceType, device_id: usize,
    ) -> String {
        let devices = match source_type {
            SourceType::Input => inputs,
            SourceType::Output => outputs,
        };
        devices.iter()
            .find(|d| d.id == device_id)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| "Dispositivo no encontrado".into())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::diarize::Correction;
    use egui_kittest::{Harness, kittest::{NodeT, Queryable}};
    use std::sync::mpsc::Sender;

    type App = Harness<'static, TranscriptorApp>;

    fn device(id: usize, name: &str) -> DeviceInfo {
        DeviceInfo { id, name: name.into(), technical_name: Some(format!("tec_{name}")) }
    }

    /// Aplicación con un micrófono y una salida, sin tocar el equipo real.
    fn app() -> (tempfile::TempDir, App) {
        app_with(vec![device(0, "Micro"), device(1, "Cascos")], vec![device(0, "Altavoz")])
    }

    fn app_with(inputs: Vec<DeviceInfo>, outputs: Vec<DeviceInfo>) -> (tempfile::TempDir, App) {
        let dir = tempfile::tempdir().unwrap();
        let env = Env { override_dir: Some(dir.path().into()), ..Default::default() };
        let mut state = TranscriptorApp::new(env, inputs, outputs);
        state.model_name = "test".into();
        let mut h = Harness::builder()
            .with_size(egui::vec2(1200.0, 1400.0))
            .build_eframe(move |_| state);
        h.step();
        (dir, h)
    }

    fn click(h: &mut App, label: &str) {
        // El texto puede repetirse en etiquetas de ayuda: interesa el control.
        h.get_all_by_label_contains(label)
            .find(|n| n.accesskit_node().role() != egui::accesskit::Role::Label).expect(label).click();
        steps(h);
    }

    fn steps(h: &mut App) {
        for _ in 0..4 {
            h.step();
        }
    }

    fn feed_audio(h: &mut App) -> Sender<AudioMessage> {
        let (tx, rx) = channel();
        h.state_mut().ui_rx = Some(rx);
        h.state_mut().stop_signal = Some(Arc::new(AtomicBool::new(false)));
        h.state_mut().is_running = true;
        tx
    }

    fn feed_video(h: &mut App) -> Sender<VideoMessage> {
        let (tx, rx) = channel();
        h.state_mut().video_rx = Some(rx);
        h.state_mut().video_stop_signal = Some(Arc::new(AtomicBool::new(false)));
        h.state_mut().video_is_running = true;
        tx
    }

    fn line(id: u64, text: &str, speaker_id: Option<usize>) -> AudioMessage {
        AudioMessage::Line { id, name: "Sala".into(), text: text.into(), speaker_id, also: None }
    }

    fn segment(text: &str, speaker_id: Option<usize>) -> VideoMessage {
        VideoMessage::Segment { timestamp: "00:01".into(), time_secs: 1.0, duration_secs: 1.0, text: text.into(), speaker_id, also: None }
    }

    /// Contenido de las minutas guardadas.
    fn saved(dir: &tempfile::TempDir) -> Vec<String> {
        std::fs::read_dir(dir.path().join("minutas")).map(|d| {
            d.map(|f| std::fs::read_to_string(f.unwrap().path()).unwrap()).collect()
        }).unwrap_or_default()
    }

    /// Espera a que el hilo de trabajo termine.
    #[track_caller]
    fn wait(h: &mut App, done: impl Fn(&TranscriptorApp) -> bool) {
        let limit = std::time::Instant::now() + Duration::from_secs(30);
        while !done(h.state()) {
            assert!(std::time::Instant::now() < limit, "sin respuesta: {}", h.state().voice_memory.status);
            thread::sleep(Duration::from_millis(20));
            h.step();
        }
    }

    #[test]
    fn late_done_after_stopping_saves_nothing() {
        let (dir, mut h) = app();
        let tx = feed_video(&mut h);
        tx.send(segment("Hola", None)).unwrap();
        h.state_mut().video_is_running = false;
        tx.send(VideoMessage::Done).unwrap();
        steps(&mut h);
        assert!(saved(&dir).is_empty());
        // Sin hablantes, la minuta no lleva el apartado de hablantes.
        h.state().save_video_transcript().unwrap();
        assert!(!saved(&dir)[0].contains("## Hablantes"));
        // La ventana de ayuda no necesita que se haya comprobado antes el sistema.
        h.state_mut().loopback_info = None;
        h.state_mut().show_loopback_setup = true;
        steps(&mut h);
        assert!(h.state().show_loopback_setup);
    }

    #[test]
    fn live_session_is_shown_corrected_and_saved() {
        let (dir, mut h) = app();
        let tx = feed_audio(&mut h);
        tx.send(AudioMessage::Status("Escuchando".into())).unwrap();
        tx.send(line(1, "Buenos días", Some(0))).unwrap();
        tx.send(line(2, "Hola", Some(0))).unwrap();
        tx.send(line(3, "Sin voz", None)).unwrap();
        // La línea 2 era de otra persona; la 99 ya no existe.
        tx.send(AudioMessage::Speakers(vec![
            Correction { line: 2, speaker: 1, also: None }, Correction { line: 99, speaker: 1, also: None },
        ])).unwrap();
        steps(&mut h);
        h.get_by_label("(Sala/Speaker 2)");
        h.get_by_label("(Sala)");
        h.state_mut().rt_speakers[0].label = "Ana".into();

        click(&mut h, "Detener Captura");
        assert!(h.state().is_stopping && h.state().is_running);
        tx.send(line(4, "Adiós", Some(0))).unwrap();
        tx.send(AudioMessage::Finished).unwrap();
        steps(&mut h);
        assert!(!h.state().is_running);
        let text = &saved(&dir)[0];
        for expected in ["- **Ana**", "(Sala/Ana) Buenos días", "(Sala/Speaker 2) Hola", "(Sala) Sin voz", "(Sala/Ana) Adiós"] {
            assert!(text.contains(expected), "falta {expected} en {text}");
        }
        click(&mut h, "Limpiar");
        assert!(h.state().live_lines.is_empty());
    }

    #[test]
    fn stopping_can_skip_the_wait() {
        let (dir, mut h) = app();
        let tx = feed_audio(&mut h);
        tx.send(line(1, "Hola", None)).unwrap();
        steps(&mut h);
        click(&mut h, "Detener Captura");
        click(&mut h, "Guardar sin esperar");
        assert_eq!(saved(&dir).len(), 1);
        assert!(tx.send(line(2, "tarde", None)).is_err(), "el trabajo pendiente debe cancelarse");
    }

    #[test]
    fn failures_are_not_hidden_when_finishing() {
        let (dir, mut h) = app();
        let tx = feed_audio(&mut h);
        tx.send(AudioMessage::Finished).unwrap();
        steps(&mut h);
        assert!(h.state().status_message.contains("No se ha detectado voz"));

        let tx = feed_audio(&mut h);
        tx.send(AudioMessage::Error("sin micro".into())).unwrap();
        tx.send(AudioMessage::Finished).unwrap();
        steps(&mut h);
        assert!(h.state().status_message.contains("sin micro"));

        let tx = feed_audio(&mut h);
        tx.send(line(1, "Hola", None)).unwrap();
        tx.send(AudioMessage::Error("se cortó".into())).unwrap();
        tx.send(AudioMessage::Finished).unwrap();
        steps(&mut h);
        assert!(h.state().status_message.contains("guardada") && h.state().status_message.contains("se cortó"));

        // Carpeta de destino imposible.
        let file = dir.path().join("f");
        std::fs::write(&file, "").unwrap();
        h.state_mut().output_dir = file.to_string_lossy().into();
        feed_audio(&mut h).send(AudioMessage::Finished).unwrap();
        steps(&mut h);
        assert!(h.state().status_message.contains("Error al guardar"));
    }

    #[test]
    fn capture_starts_and_reports_missing_device() {
        let (dir, mut h) = app();
        let models = dir.path().join("models");
        std::fs::create_dir(&models).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-test-tiny.bin");
        std::fs::copy(fixture, models.join("ggml-test.bin")).unwrap();
        click(&mut h, "Iniciar Captura");
        wait(&mut h, |a| !a.is_running);
        assert!(h.state().status_message.starts_with('❌'), "{}", h.state().status_message);

        std::fs::write(models.join("ggml-test.bin"), "roto").unwrap();
        click(&mut h, "Iniciar Captura");
        wait(&mut h, |a| !a.is_running);
        assert!(h.state().status_message.contains("Error cargando"));

        h.state_mut().interlocutors[0].is_active = false;
        click(&mut h, "Iniciar Captura");
        assert!(h.state().status_message.contains("al menos una fuente"));
    }

    #[test]
    fn video_results_are_shown_and_saved() {
        let (dir, mut h) = app();
        click(&mut h, "Vídeo");
        h.state_mut().pick_file = || None;
        click(&mut h, "Seleccionar archivo");
        assert!(h.state().video_file_path.is_none());
        h.state_mut().pick_file = || Some("/tmp/mi reunión.mp4".into());
        click(&mut h, "Seleccionar archivo");
        h.get_by_label("mi reunión.mp4");

        let tx = feed_video(&mut h);
        let entry = |start_secs, end_secs, speaker_id| TimelineEntry { start_secs, end_secs, speaker_id };
        tx.send(VideoMessage::Timeline { entries: vec![entry(0.0, 5.0, 0), entry(5.0, 9.0, 7)], num_speakers: 1, total_duration: 10.0 }).unwrap();
        tx.send(VideoMessage::Status("Transcribiendo".into())).unwrap();
        tx.send(VideoMessage::Progress(0.5)).unwrap();
        tx.send(VideoMessage::DiarizeWarning("⏳ voces".into())).unwrap();
        tx.send(segment("Hola", Some(1))).unwrap();
        tx.send(segment("Sin voz", None)).unwrap();
        steps(&mut h);
        h.get_by_label("(Speaker 2)");
        tx.send(VideoMessage::DiarizeWarning("✅ 2 hablantes".into())).unwrap();
        tx.send(VideoMessage::Done).unwrap();
        steps(&mut h);
        assert!(saved(&dir)[0].contains("[00:01] (Speaker 2) Hola"));

        click(&mut h, "💾 Guardar");
        assert!(h.state().video_status.contains("Guardado en"));
        let file = dir.path().join("f");
        std::fs::write(&file, "").unwrap();
        h.state_mut().output_dir = file.to_string_lossy().into();
        click(&mut h, "💾 Guardar");
        assert!(h.state().video_status.contains("Error al guardar"));
        let tx = feed_video(&mut h);
        tx.send(VideoMessage::Done).unwrap();
        steps(&mut h);
        assert!(h.state().video_status.contains("Error al guardar"));

        h.state_mut().video_total_duration = 0.0;
        steps(&mut h);
        click(&mut h, "Limpiar");
        assert!(h.state().video_segments.is_empty());
        assert!(h.state().save_video_transcript().is_err());
        h.state_mut().video_file_path = None;
        h.state_mut().start_video_transcription();
        assert!(!h.state().video_is_running);
    }

    #[test]
    fn video_runs_fails_and_cancels() {
        let (_dir, mut h) = app();
        click(&mut h, "Vídeo");
        h.state_mut().video_file_path = Some("/no/existe.mp4".into());
        steps(&mut h);
        click(&mut h, "▶ Transcribir");
        wait(&mut h, |a| !a.video_is_running);
        assert!(h.state().video_status.contains("no encontrado"));

        feed_video(&mut h);
        steps(&mut h);
        click(&mut h, "Cancelar");
        assert!(h.state().video_status.contains("Cancelado"));
    }

    #[test]
    fn settings_edit_sources_language_and_diarization() {
        let (_dir, mut h) = app();
        click(&mut h, "Configuración");
        click(&mut h, "Activar diferenciación");
        assert!(h.query_all_by_label("umbral de parecido").next().is_some());
        click(&mut h, "Nº manual");
        assert_eq!(h.state().diarize_config.mode, DiarizeMode::Manual);

        click(&mut h, "Entrada (Micrófono)");
        click(&mut h, "Salida (Loopback)");
        assert_eq!(h.state().interlocutors.len(), 3);
        h.state_mut().interlocutors[2].name = "Sala".into();
        h.get_all_by_label("🗑").next().unwrap().click();
        steps(&mut h);
        // Quitar una fuente no renombra las demás ni repite identificadores.
        assert_eq!(h.state().interlocutors[1].name, "Sala");
        h.state_mut().remove_profile(99);
        click(&mut h, "Entrada (Micrófono)");
        assert_eq!(h.state().interlocutors[2].id, 3);

        choose(&mut h, "English", "Español");
        assert_eq!(h.state().lang_config.source_lang, Some("es"));
        choose(&mut h, "Original (sin traducción)", "English (traducir)");
        assert!(h.state().lang_config.translate_to_english);
        h.state_mut().interlocutors.truncate(1);
        steps(&mut h);
        choose(&mut h, "Micro", "Cascos");
        assert_eq!(h.state().interlocutors[0].technical_name.as_deref(), Some("tec_Cascos"));
        h.state_mut().interlocutors[0].device_id = 99;
        h.state_mut().is_running = true;
        steps(&mut h);
        assert!(combo(&h, "Dispositivo no encontrado").is_some());
    }

    /// Desplegable cuyo valor actual es `value`.
    fn combo<'a>(h: &'a App, value: &'a str) -> Option<egui_kittest::Node<'a>> {
        h.query_all_by_role(egui::accesskit::Role::ComboBox).find(|n| n.value().as_deref() == Some(value))
    }

    /// Abre un desplegable por su valor actual y elige una opción.
    fn choose(h: &mut App, current: &str, option: &str) {
        combo(h, current).expect(current).click();
        steps(h);
        h.get_by_label(option).click();
        steps(h);
    }

    #[test]
    fn model_can_be_chosen() {
        let (_dir, mut h) = app();
        choose(&mut h, "test", WHISPER_MODELS[0].1);
        assert_eq!(h.state().model_name, "small");
    }

    #[test]
    fn missing_outputs_open_the_guide() {
        let (_dir, mut h) = app_with(vec![], vec![]);
        assert!(h.state().show_loopback_setup && h.state().interlocutors.is_empty());
        h.state_mut().loopback_info = Some(LoopbackInfo {
            status: LoopbackStatus::RequiresSetup, message: "Falta".into(),
            instructions: vec!["Paso 1".into(), "".into()], loopback_devices: vec![],
        });
        steps(&mut h);
        h.get_by_label("Paso 1");
        click(&mut h, "Actualizar Dispositivos");
        h.state_mut().set_devices(vec![], vec![device(0, "Altavoz")]);
        assert!(!h.state().show_loopback_setup);
        h.state_mut().set_devices(vec![], vec![]);
        assert!(h.state().show_loopback_setup);
        steps(&mut h);
        click(&mut h, "Cerrar");
        assert!(!h.state().show_loopback_setup);

        h.state_mut().all_output_devices.clear();
        click(&mut h, "Configuración");
        click(&mut h, "Salida (Loopback)");
        assert!(h.state().show_loopback_setup);
        h.state_mut().loopback_info = Some(LoopbackInfo {
            status: LoopbackStatus::Available, message: "Bien".into(),
            instructions: vec![], loopback_devices: vec![device(0, "Altavoz")],
        });
        steps(&mut h);
        h.get_by_label_contains("• Altavoz");
        click(&mut h, "Cerrar");
        click(&mut h, "Configurar Captura");
        assert!(h.state().show_loopback_setup);
    }

    /// El diálogo real, en un proceso sin escritorio: no puede abrirse y devuelve `None`.
    #[test]
    #[cfg(target_os = "linux")]
    fn file_dialog_without_desktop() {
        if std::env::var_os("TRANSCRIPTOR_TEST_DIALOG").is_some() {
            assert!(pick_media_file().is_none() && pick_models_folder().is_none());
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "ui::tests::file_dialog_without_desktop"])
            .env("TRANSCRIPTOR_TEST_DIALOG", "1")
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/no/existe")
            .env("PATH", "")
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .status()
            .unwrap();
        assert!(status.success());
    }

    #[test]
    fn default_app_uses_this_computer() {
        let app = TranscriptorApp::default();
        assert!(!app.output_dir.is_empty() && !app.model_name.is_empty());
    }

    // ── Ajustes nuevos ────────────────────────────────────────────────────

    use crate::diarize::SpeakerVoice;
    use crate::voice_memory::tests::memory;

    /// Sustituye el almacén de claves y la contraseña del sistema por otros simulados.
    fn fake_voice_memory(dir: &tempfile::TempDir, h: &mut App) {
        h.state_mut().voice_memory = memory(dir.path()).0;
        h.state_mut().diarize_config.enabled = true;
    }

    /// Cuadro de texto con ese contenido.
    fn name_field<'a>(h: &'a App, value: &str) -> egui_kittest::Node<'a> {
        h.get_all_by_role(egui::accesskit::Role::TextInput).find(|n| n.value().as_deref() == Some(value)).expect(value)
    }

    fn voices(who: &[usize]) -> Vec<SpeakerVoice> {
        who.iter().enumerate().map(|(speaker, &w)| SpeakerVoice {
            speaker, embedding: crate::diarize::tests::voice(w, 0), windows: 30,
        }).collect()
    }

    #[test]
    fn voice_memory_is_optional_and_works_across_sessions() {
        let (dir, mut h) = app();
        fake_voice_memory(&dir, &mut h);
        assert!(!h.state().settings.voice_memory && !h.state().settings.summary, "desactivados por defecto");
        click(&mut h, "Configuración");
        click(&mut h, "Recordar las voces");
        assert!(Settings::load(dir.path()).voice_memory, "el ajuste se conserva");

        // Primera reunión: se pone nombre a una voz.
        click(&mut h, "Transcripción");
        click(&mut h, "Desbloquear huellas");
        wait(&mut h, |a| a.voice_memory.voices.is_some());
        let tx = feed_audio(&mut h);
        tx.send(line(1, "Hola", Some(0))).unwrap();
        tx.send(line(2, "Buenas", Some(1))).unwrap();
        tx.send(AudioMessage::Voices(voices(&[0, 1]))).unwrap();
        steps(&mut h);
        h.state_mut().rt_speakers[0].label = "Ana".into();
        tx.send(AudioMessage::Finished).unwrap();
        steps(&mut h);
        wait(&mut h, |a| a.voice_memory.count == 1);

        // Otra persona recibe nombre después, escribiéndolo en su cuadro.
        name_field(&h, "Speaker 2").click();
        steps(&mut h);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        name_field(&h, "Speaker 2").type_text("Luis");
        steps(&mut h);
        h.key_press(egui::Key::Tab);
        steps(&mut h);
        assert_eq!(h.state().rt_speakers[1].label, "Luis");
        wait(&mut h, |a| a.voice_memory.count == 2);

        // En un vídeo posterior se reconoce a las dos.
        click(&mut h, "Vídeo");
        let tx = feed_video(&mut h);
        tx.send(VideoMessage::Voices(voices(&[1, 0, 5]))).unwrap();
        tx.send(VideoMessage::Timeline { entries: vec![], num_speakers: 3, total_duration: 9.0 }).unwrap();
        tx.send(VideoMessage::Segment {
            timestamp: "00:01".into(), time_secs: 1.0, duration_secs: 1.0, text: "¡Qué va!".into(),
            speaker_id: Some(0), also: Some(1),
        }).unwrap();
        tx.send(VideoMessage::Done).unwrap();
        steps(&mut h);
        h.get_by_label("(Luis + Ana)");
        let labels: Vec<_> = h.state().video_speakers.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(labels, ["Luis", "Ana", "Speaker 3"]);
        name_field(&h, "Speaker 3").click();
        steps(&mut h);
        h.key_press(egui::Key::Tab);
        steps(&mut h);

        // Ajustes: ver, borrar una, borrar todas.
        wait(&mut h, |a| !a.voice_memory.is_busy());
        click(&mut h, "Configuración");
        h.get_by_label_contains("• Ana (7 d)");
        h.get_by_label("Borrar todas las huellas de voz");
        h.state_mut().voice_memory.query = "Ana".into();
        steps(&mut h);
        click(&mut h, "Eliminar esta huella de voz");
        wait(&mut h, |a| a.voice_memory.count == 1);
        click(&mut h, "🔒 Bloquear");
        assert!(h.state().voice_memory.voices.is_none());
        click(&mut h, "Ver nombres");
        wait(&mut h, |a| a.voice_memory.voices.is_some());
        h.state_mut().voice_memory.query.clear();
        steps(&mut h);
        click(&mut h, "Borrar todas las huellas de voz");
        wait(&mut h, |a| a.voice_memory.count == 0);

        // Caducidad.
        h.get_all_by_role(egui::accesskit::Role::Slider).last().unwrap().focus();
        steps(&mut h);
        h.key_press(egui::Key::ArrowLeft);
        steps(&mut h);
        assert_eq!(Settings::load(dir.path()).voice_days, 6);

        // Al desactivarlo se bloquea y no se guarda nada más.
        click(&mut h, "Recordar las voces");
        assert!(h.state().voice_memory.voices.is_none());
        h.state_mut().remember_voices();
        assert_eq!(h.state().voice_memory.count, 0);
    }

    #[test]
    fn password_is_requested_when_starting_with_voice_memory() {
        let (dir, mut h) = app();
        fake_voice_memory(&dir, &mut h);
        h.state_mut().settings.voice_memory = true;
        h.state_mut().prepare_voices();
        assert!(h.state().voice_memory.is_busy());
        wait(&mut h, |a| a.voice_memory.voices.is_some());
    }

    #[test]
    fn overlapped_lines_show_both_people() {
        let (_dir, mut h) = app();
        let tx = feed_audio(&mut h);
        tx.send(AudioMessage::Line {
            id: 1, name: "Sala".into(), text: "Sí, sí".into(), speaker_id: Some(0), also: Some(1),
        }).unwrap();
        steps(&mut h);
        h.get_by_label("(Sala/Speaker 1 + Speaker 2)");
        tx.send(AudioMessage::Speakers(vec![Correction { line: 1, speaker: 1, also: None }])).unwrap();
        steps(&mut h);
        h.get_by_label("(Sala/Speaker 2)");
    }

    #[test]
    fn summaries_explain_when_they_cannot_run() {
        let (_dir, mut h) = app();
        h.state_mut().rt_summary.job = Some(SummaryJob::spawn(|_, _, _| panic!("fallo simulado")));
        wait(&mut h, |a| a.rt_summary.job.is_none());
        assert!(h.state().rt_summary.status.contains("interrumpido"));

        egui::__run_test_ui(|ui| h.state_mut().summary_settings_ui(ui, false));
        assert!(!h.state().settings.summary);
    }

    #[test]
    fn models_folder_can_be_changed_and_its_contents_moved() {
        let (dir, mut h) = app();
        let other = tempfile::tempdir().unwrap();
        let default = dir.path().join("models");
        std::fs::create_dir(&default).unwrap();
        std::fs::write(default.join("ggml-small.bin"), "modelo").unwrap();
        click(&mut h, "Configuración");

        // Escribiéndola a mano.
        name_field(&h, default.to_str().unwrap()).click();
        steps(&mut h);
        h.state_mut().models_edit = "relativa".into();
        h.key_press(egui::Key::Tab);
        steps(&mut h);
        assert!(h.state().models_status.contains("ruta completa"));
        assert_eq!(h.state().env.models_dir(), default);

        // Con el diálogo.
        h.state_mut().pick_folder = || None;
        click(&mut h, "Elegir carpeta");
        h.state_mut().pick_folder = || Some("también relativa".into());
        click(&mut h, "Elegir carpeta");
        assert_eq!(h.state().env.models_dir(), default);
        h.state_mut().set_models_dir(default.to_str().unwrap()); // la misma: sin cambios
        assert!(h.state().settings.models_dir.is_none());
        let new = other.path().join("mis modelos");
        h.state_mut().set_models_dir(new.to_str().unwrap());
        steps(&mut h);
        assert_eq!(Settings::load(dir.path()).models_dir.as_deref(), Some(new.as_path()));
        h.get_by_label_contains("quedan 0.0 GB");
        click(&mut h, "Moverlos a la carpeta nueva");
        wait(&mut h, |a| a.models_move.is_none());
        assert!(new.join("ggml-small.bin").exists() && !default.join("ggml-small.bin").exists());
        assert!(h.state().models_status.contains("movidos") && h.state().old_models_dir.is_none());

        // El siguiente arranque la recuerda.
        let env = Env { override_dir: Some(dir.path().into()), ..Default::default() };
        let next = TranscriptorApp::new(env, vec![], vec![]);
        assert_eq!((next.env.models_dir(), next.model_name.as_str()), (new.clone(), "small"));

        // Si ya había otra versión, no se pisa.
        std::fs::write(default.join("ggml-small.bin"), "otro").unwrap();
        h.state_mut().start_models_move(default.clone());
        assert!(h.state().models_problem().unwrap().contains("Espera"));
        wait(&mut h, |a| a.models_move.is_none());
        assert!(h.state().models_status.starts_with('❌'));

        // Disco desconectado: se avisa en lugar de volver a descargar.
        std::fs::remove_dir_all(&new).unwrap();
        h.state_mut().start_audio_capture();
        assert!(!h.state().is_running && h.state().status_message.contains("conectado"));
        h.state_mut().video_file_path = Some("/x.mp4".into());
        h.state_mut().start_video_transcription();
        assert!(!h.state().video_is_running && h.state().video_status.contains("conectado"));
        steps(&mut h);
        click(&mut h, "Descargar ahora");
        assert!(h.state().llm_download.status.contains("conectado"));

        click(&mut h, "Usar la de por defecto");
        assert_eq!((h.state().env.models_dir(), &h.state().settings.models_dir), (default, &None));
        assert!(h.state().models_problem().is_none());
    }

    /// Un carácter que no está en la fuente se ve como un cuadrado vacío.
    #[test]
    fn every_icon_exists_in_the_font() {
        let ctx = egui::Context::default();
        ctx.run_ui(Default::default(), |_| ()).textures_delta.clear();
        let mut missing = Vec::new();
        for file in std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("src")).unwrap() {
            let path = file.unwrap().path();
            let source = std::fs::read_to_string(&path).unwrap();
            let shown = source.split("#[cfg(test)]\n").next().unwrap();
            for line in shown.lines().filter(|l| !l.trim_start().starts_with("//")) {
                let text = line.split(" // ").next().unwrap();
                let absent = |c: &char| !ctx.fonts_mut(|f| f.has_glyph(&egui::FontId::default(), *c));
                missing.extend(text.chars().filter(|c| !c.is_ascii() && *c != '。').filter(absent));
            }
        }
        assert!(missing.is_empty(), "{missing:#?}");
    }

    #[test]
    fn transcripts_fill_the_window() {
        let (_dir, mut h) = app();
        for tab in ["Transcripción", "Vídeo"] {
            click(&mut h, tab);
            let bottom = h.get_by_label("🗑 Limpiar").rect().bottom();
            assert!((1370.0..=1400.0).contains(&bottom), "{tab}: {bottom}");
        }
    }

    #[test]
    fn settings_that_cannot_be_saved_are_reported() {
        let (dir, mut h) = app();
        std::fs::create_dir(dir.path().join(crate::settings::FILE)).unwrap();
        h.state_mut().save_settings();
        assert!(h.state().status_message.contains("ajustes"));
    }

    #[cfg(target_os = "linux")]
    mod summaries {
        use super::*;

        fn with_summary(timing: SummaryTiming) -> (tempfile::TempDir, App) {
            let (dir, mut h) = app();
            llm::tests::install_fake(dir.path());
            h.state_mut().settings.summary = true;
            h.state_mut().settings.summary_timing = timing;
            (dir, h)
        }

        #[test]
        fn settings_always_state_the_cost() {
            let (dir, mut h) = app();
            click(&mut h, "Configuración");
            h.get_by_label_contains("Es una descarga en local: ocupa 2.9 GB de disco y usa unos 3.5 GB de RAM");
            assert_eq!(h.state().settings.summary_timing, SummaryTiming::Parallel);
            choose(&mut h, llm::MODELS[0].label, llm::MODELS[1].label);
            h.get_by_label_contains("ocupa 1.4 GB de disco y usa unos 1.7 GB");
            click(&mut h, "Añadir un resumen");
            click(&mut h, "En serie");
            let saved = Settings::load(dir.path());
            assert!(saved.summary && saved.summary_timing == SummaryTiming::Serial);

            // Descarga anticipada: se cancela, y con todo instalado ya no hace falta.
            h.state_mut().llm_download.job = Some(SummaryJob::spawn(|_, _, stop| {
                while !llm::stopped(stop) {
                    thread::sleep(Duration::from_millis(5));
                }
                Ok(String::new())
            }));
            steps(&mut h);
            click(&mut h, "Cancelar descarga");
            assert!(h.state().llm_download.job.is_none());
            // Una carpeta de modelos imposible: el fallo se explica sin salir a la red.
            std::fs::write(dir.path().join("llm"), "").unwrap();
            click(&mut h, "Descargar ahora");
            wait(&mut h, |a| a.llm_download.job.is_none());
            steps(&mut h);
            h.get_by_label_contains("No se ha podido");
            std::fs::remove_file(dir.path().join("llm")).unwrap();
            llm::tests::install_fake(dir.path());
            steps(&mut h);
            h.get_by_label("✅ Modelo listo");
            h.get_by_label_contains("Ya descargado en local");
        }

        #[test]
        fn live_summary_is_added_to_the_minute_with_names() {
            let (dir, mut h) = with_summary(SummaryTiming::Parallel);
            h.state_mut().start_parallel_summary(false);
            let tx = feed_audio(&mut h);
            let long = "palabra ".repeat(400);
            for i in 0..30 {
                tx.send(line(i, &long, Some(0))).unwrap();
            }
            steps(&mut h);
            assert!(h.state().rt_summary.sent > 0, "en paralelo se envía mientras se transcribe");
            h.state_mut().rt_speakers[0].label = "Ana".into();
            tx.send(AudioMessage::Finished).unwrap();
            wait(&mut h, |a| !a.rt_summary.text.is_empty());
            steps(&mut h);
            assert!(saved(&dir)[0].contains("## Resumen automático"));
            assert!(saved(&dir)[0].contains("Ana saluda"), "{}", saved(&dir)[0]);
            click(&mut h, "Copiar resumen");

            // Limpiar durante la captura empieza de nuevo; en reposo lo retira.
            h.state_mut().rt_summary.sent = 9;
            h.state_mut().is_running = true;
            steps(&mut h);
            click(&mut h, "Limpiar");
            assert_eq!(h.state().rt_summary.sent, 0);
            h.state_mut().is_running = false;
            steps(&mut h);
            click(&mut h, "Limpiar");
            assert!(h.state().rt_summary.text.is_empty());
        }

        #[test]
        fn a_new_session_does_not_lose_the_previous_summary() {
            let (dir, mut h) = with_summary(SummaryTiming::Serial);
            click(&mut h, "Vídeo");
            let tx = feed_video(&mut h);
            tx.send(segment("Hola", Some(0))).unwrap();
            tx.send(segment("Sin voz", None)).unwrap();
            steps(&mut h);
            h.state_mut().video_speakers[0].label = "Ana".into();
            tx.send(VideoMessage::Done).unwrap();
            steps(&mut h);
            h.state_mut().retire_summary(true);
            h.state_mut().video_speakers.clear();
            wait(&mut h, |a| a.old_summaries.is_empty());
            assert!(saved(&dir)[0].contains("Ana saluda"));

            // En el vídeo actual, «Guardar» también incluye el resumen.
            h.state_mut().video_summary.text = "### Resumen\nSpeaker 1 opina".into();
            let path = h.state().save_video_transcript().unwrap();
            assert!(std::fs::read_to_string(path).unwrap().contains("opina"));
            h.state_mut().video_is_running = true;
            h.state_mut().video_summary.sent = 5;
            steps(&mut h);
            click(&mut h, "Limpiar");
            assert_eq!(h.state().video_summary.sent, 0);
        }

        #[test]
        fn parallel_video_and_missing_minute() {
            let (dir, mut h) = with_summary(SummaryTiming::Parallel);
            h.state_mut().start_parallel_summary(true);
            let tx = feed_video(&mut h);
            tx.send(segment("Hola", None)).unwrap();
            steps(&mut h);
            tx.send(VideoMessage::Done).unwrap();
            steps(&mut h);
            h.state_mut().video_summary.minute = Some(dir.path().join("no/existe.md"));
            wait(&mut h, |a| !a.video_summary.text.is_empty());
            assert!(h.state().video_summary.status.contains("No se pudo añadir"));
        }
    }
}
