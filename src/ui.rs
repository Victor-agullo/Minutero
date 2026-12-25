use anyhow::{Result, anyhow};
use chrono::Local;
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::thread;
use std::time::Duration;

use crate::audio::audio_thread_main;
use crate::capture;
use crate::data::{
    AudioMessage, DeviceInfo, DiarizeConfig, DiarizeMode, InterlocutorProfile,
    LanguageConfig, LiveLine, SourceType, SpeakerInfo, TimelineEntry, TranscriptSegment,
    View, VideoMessage, SPEAKER_COLORS, SOURCE_LANGUAGES,
};
use crate::models::{WHISPER_MODELS, default_whisper_model};
use crate::paths::Env;
use crate::system_audio::{LoopbackInfo, LoopbackStatus, check_loopback_status};
use crate::video::video_transcription_thread;

pub struct TranscriptorApp {
    // ── Navegación ─────────────────────────────────────────────────────────
    pub current_view: View,

    // ── Entorno ────────────────────────────────────────────────────────────
    pub env: Env,
    /// Diálogo para elegir archivo (sustituible en las pruebas).
    pub pick_file: fn() -> Option<PathBuf>,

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
    pub fn new(env: Env, inputs: Vec<DeviceInfo>, outputs: Vec<DeviceInfo>) -> Self {
        let mut app = Self {
            current_view: View::Transcription,
            pick_file: pick_media_file,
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

fn pick_media_file() -> Option<PathBuf> {
    rfd::FileDialog::new()
        // Filtros separados: en Linux/GTK un único grupo con muchas
        // extensiones a veces no muestra todos los archivos correctamente.
        .add_filter("Vídeo", &["mp4", "mkv", "avi", "mov", "webm", "m4v", "ts", "wmv"])
        .add_filter("Audio", &["mp3", "wav", "flac", "ogg", "m4a", "aac", "opus", "wma", "aiff"])
        .add_filter("Todos los archivos", &["*"])
        .pick_file()
}

impl eframe::App for TranscriptorApp {
    // eframe 0.34: firma corregida — recibe &mut egui::Ui en lugar de &egui::Context.
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_messages();

        // egui 0.34: Panel::top/central + show_inside(ui) en lugar de TopBottomPanel + show(ctx)
        egui::Panel::top("top_panel").show_inside(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.current_view, View::Transcription, "🎙 Transcripción");
                ui.selectable_value(&mut self.current_view, View::Video, "🎬 Vídeo");
                ui.selectable_value(&mut self.current_view, View::Settings, "⚙️ Configuración");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add_space(10.0);
                    ui.label(format!("Modelo: ggml-{}.bin", self.model_name));
                    if self.diarize_config.enabled {
                        ui.colored_label(egui::Color32::from_rgb(66, 133, 244), "🔊 Diarización");
                    }
                });
            });
        });

        egui::CentralPanel::default().show_inside(ui, |ui| {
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
        if self.is_running || self.video_is_running {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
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
                AudioMessage::Line { id, name, text, speaker_id } => {
                    if let Some(sid) = speaker_id {
                        self.ensure_rt_speaker(sid);
                    }
                    self.live_lines.push(LiveLine { id, name, text, speaker_id });
                }
                AudioMessage::Speakers(corrections) => {
                    for (id, sid) in corrections {
                        self.ensure_rt_speaker(sid);
                        if let Some(line) = self.live_lines.iter_mut().find(|l| l.id == id) {
                            line.speaker_id = Some(sid);
                        }
                    }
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
                VideoMessage::Segment { timestamp, time_secs, duration_secs, text, speaker_id } => {
                    if let Some(sid) = speaker_id {
                        self.ensure_video_speaker(sid);
                    }
                    self.video_segments.push(TranscriptSegment {
                        timestamp,
                        time_secs,
                        duration_secs,
                        text,
                        speaker_id,
                    });
                }
                VideoMessage::Timeline { entries, num_speakers, total_duration } => {
                    self.video_timeline = entries;
                    self.video_total_duration = total_duration;
                    for i in 0..num_speakers {
                        self.ensure_video_speaker(i);
                    }
                }
                VideoMessage::Done => {
                    if self.video_is_running {
                        self.video_is_running = false;
                        self.video_status = "✅ Transcripción completada.".into();
                        if let Err(e) = self.save_video_transcript() {
                            self.video_status = format!("❌ Error al guardar: {:?}", e);
                        }
                    }
                }
                VideoMessage::Error(e) => {
                    self.video_is_running = false;
                    self.video_status = format!("❌ Error: {}", e);
                }
                VideoMessage::DiarizeWarning(w) => {
                    self.video_diarize_warning = w;
                }
            }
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

        let (tx, rx) = channel::<AudioMessage>();
        self.ui_rx = Some(rx);

        let stop = Arc::new(AtomicBool::new(false));
        self.stop_signal = Some(stop.clone());

        let model = self.model_name.clone();
        let models_dir = self.env.models_dir();
        let n = active.len();
        let lang = self.lang_config.clone();
        let diarize = self.diarize_config.clone();

        self.rt_speakers.clear();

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
            // Conservar el error que explica por qué no hay texto.
            if !self.status_message.starts_with('❌') {
                self.status_message = "Captura detenida. No se ha detectado voz.".into();
            }
            return;
        }
        let failure = Some(&self.status_message).filter(|s| s.starts_with('❌')).map(|s| format!(" {s}"));
        self.status_message = match self.save_transcript() {
            Ok(path) => format!(
                "✅ Captura detenida. Minuta guardada en: {}{}", path.display(), failure.unwrap_or_default()
            ),
            Err(e) => format!("⚠️ Captura detenida. Error al guardar minuta: {e:?}"),
        };
    }

    fn model_combo(&mut self, ui: &mut egui::Ui, id: &str) {
        egui::ComboBox::from_id_salt(id)
            .selected_text(&self.model_name)
            .width(180.0)
            .show_ui(ui, |ui| {
                for (name, label) in WHISPER_MODELS {
                    ui.selectable_value(&mut self.model_name, name.into(), label);
                }
            });
    }

    /// Nombres de los hablantes detectados, editables.
    fn speaker_editor(ui: &mut egui::Ui, speakers: &mut [SpeakerInfo]) {
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new("Hablantes:").strong());
            for sp in speakers {
                ui.colored_label(Self::speaker_color_egui(sp.color), "●");
                ui.add(
                    egui::TextEdit::singleline(&mut sp.label)
                        .desired_width(100.0)
                        .hint_text(format!("Speaker {}", sp.id + 1)),
                );
                ui.add_space(8.0);
            }
        });
    }

    fn transcriber_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("🎙️ Transcripción en Tiempo Real");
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

        if !self.rt_speakers.is_empty() {
            Self::speaker_editor(ui, &mut self.rt_speakers);
        }

        ui.add_space(10.0);
        ui.label("📝 Minuta (Interlocutor) Texto:");

        egui::ScrollArea::vertical()
            .max_height(400.0)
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

        if ui.button("🗑️ Limpiar").clicked() {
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
        if !self.video_speakers.is_empty() && !self.video_is_running {
            Self::speaker_editor(ui, &mut self.video_speakers);
        }

        ui.separator();

        // Transcripción
        ui.label("📝 Transcripción [HH:MM:SS] (Speaker) texto:");

        egui::ScrollArea::vertical()
            .max_height(320.0)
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
                                ui.colored_label(color, format!("({})", sp.label));
                            }

                        ui.label(&seg.text);
                    });
                }
            });

        ui.horizontal(|ui| {
            if ui.button("🗑️ Limpiar").clicked() {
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
        painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0, egui::Color32::from_gray(80)), egui::StrokeKind::Outside);
    }

    fn start_video_transcription(&mut self) {
        let file_path = match &self.video_file_path {
            Some(p) => p.clone(),
            None => return,
        };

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
            let speaker_label = seg.speaker_id
                .and_then(|sid| self.video_speakers.get(sid))
                .map(|sp| format!(" ({})", sp.label))
                .unwrap_or_default();

            content.push_str(&format!("[{}]{} {}\n", seg.timestamp, speaker_label, seg.text));
        }

        std::fs::write(&output_path, content)?;
        Ok(output_path)
    }

    // ── Pestaña: Configuración ─────────────────────────────────────────────

    fn settings_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("⚙️ Configuración de Interlocutores y Audio");
        ui.separator();

        // ── Idioma ────────────────────────────────────────────────────────
        ui.label(egui::RichText::new("🌐 Idioma").strong());
        ui.add_space(4.0);

        ui.add_enabled_ui(!self.is_running, |ui| {
            ui.horizontal(|ui| {
                ui.label("Idioma original:");
                egui::ComboBox::from_id_salt("lang_source")
                    .selected_text(self.lang_config.source_label())
                    .width(160.0)
                    .show_ui(ui, |ui| {
                        for (label, code) in SOURCE_LANGUAGES {
                            ui.selectable_value(&mut self.lang_config.source_lang, *code, *label);
                        }
                    });

                ui.add_space(16.0);

                ui.label("Idioma destino:");
                egui::ComboBox::from_id_salt("lang_dest")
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
                            ui.label("Nº de hablantes:");
                            ui.add(
                                egui::DragValue::new(&mut self.diarize_config.num_speakers)
                                    .range(2..=10)
                                    .speed(0.1),
                            );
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

        // ── Loopback ──────────────────────────────────────────────────────
        ui.horizontal(|ui| {
            if ui.button("📊 Configurar Captura de Salida").clicked() {
                self.open_loopback_setup();
            }
            let n = self.all_output_devices.len();
            if n > 0 {
                ui.colored_label(egui::Color32::GREEN, format!("✅ {} dispositivos loopback", n));
            } else {
                ui.colored_label(egui::Color32::YELLOW, "⚠️ Sin dispositivos de salida");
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
                        self.status_message = "⚠️ Configure dispositivos loopback primero".into();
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

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (idx, profile) in self.interlocutors.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut profile.is_active, "");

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

                    egui::ComboBox::from_id_salt(profile.id)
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

                    ui.add(
                        egui::TextEdit::singleline(&mut profile.name)
                            .desired_width(130.0)
                            .hint_text(format!("Interlocutor {}", profile.id)),
                    );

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
                egui::RichText::new("⚠️ Detenga la captura para cambiar la configuración.")
                    .color(egui::Color32::YELLOW),
            );
        }

        ui.separator();
        ui.label("Ruta de guardado de minutas (Markdown):");
        ui.add_enabled(
            !self.is_running,
            egui::TextEdit::singleline(&mut self.output_dir).desired_width(300.0),
        );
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
            "⚠️ No se detectaron dispositivos loopback".into()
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
        match line.speaker_id.and_then(|s| self.rt_speakers.get(s)) {
            Some(speaker) => format!("{}/{}", line.name, speaker.label),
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
        AudioMessage::Line { id, name: "Sala".into(), text: text.into(), speaker_id }
    }

    fn segment(text: &str, speaker_id: Option<usize>) -> VideoMessage {
        VideoMessage::Segment { timestamp: "00:01".into(), time_secs: 1.0, duration_secs: 1.0, text: text.into(), speaker_id }
    }

    /// Contenido de las minutas guardadas.
    fn saved(dir: &tempfile::TempDir) -> Vec<String> {
        std::fs::read_dir(dir.path().join("minutas")).map(|d| {
            d.map(|f| std::fs::read_to_string(f.unwrap().path()).unwrap()).collect()
        }).unwrap_or_default()
    }

    /// Espera a que el hilo de trabajo termine.
    fn wait(h: &mut App, done: impl Fn(&TranscriptorApp) -> bool) {
        let limit = std::time::Instant::now() + Duration::from_secs(60);
        while !done(h.state()) {
            assert!(std::time::Instant::now() < limit, "el hilo de trabajo no responde");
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
        tx.send(AudioMessage::Speakers(vec![(2, 1), (99, 1)])).unwrap();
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
            assert!(pick_media_file().is_none());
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
}
