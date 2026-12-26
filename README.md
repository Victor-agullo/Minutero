# Minutador de Transcripción Multicanal

![Rust](https://img.shields.io/badge/Made_with-Rust-orange?style=flat-square)
![Whisper](https://img.shields.io/badge/Model-OpenAI_Whisper-blueviolet?style=flat-square)
![Diarización](https://img.shields.io/badge/Diarización-Wespeaker_ResNet293-informational?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-Vulkan_·_CUDA_·_ROCm_·_Metal-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Experimental-yellow?style=flat-square)

Aplicación de escritorio escrita en Rust para transcribir audio de forma completamente **local** usando el modelo **Whisper** de OpenAI. Captura múltiples fuentes de audio simultáneamente (micrófono y audio del sistema), identifica quién habla en cada momento mediante **diarización de voz**, y transcribe archivos de vídeo/audio con timestamps.

Todo el procesamiento ocurre en tu equipo: no se envía ningún dato a la nube.

---

## ⚠️ Estado del soporte multiplataforma

| Plataforma | Estado | Notas |
|---|---|---|
| 🐧 Linux | ✅ Probado | PulseAudio y PipeWire. GPU: Vulkan, CUDA, ROCm, Intel oneAPI |
| 🪟 Windows | 🧪 Experimental | Windows 10/11 de 64 bits. GPU: Vulkan, CUDA |
| 🍎 macOS | 🧪 Experimental | GPU: Metal (Apple Silicon). Captura del sistema desde macOS 14.6 |

> Se agradecen PRs e issues para mejorar la estabilidad en Windows y macOS.

---

## ✨ Características

- **Transcripción local en tiempo real** — Sin nube, sin suscripción. Privacidad total.
- **Identificación de hablantes** — Reconoce quién habla en cada momento por su voz ([Wespeaker ResNet293](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM)), en vivo y en archivos. Puedes indicar cuántas personas hay o dejar que lo deduzca, y cambiarles el nombre.
- **Voces superpuestas** — Si dos personas hablan a la vez, la línea lleva los dos nombres («Ana + Luis»).
- **Recuerdo de voces** *(opcional)* — Reconoce en próximas reuniones a quien ya hayas puesto nombre. Cifrado, con la contraseña del sistema y con caducidad de una semana como máximo.
- **Resumen con acuerdos y tareas** *(opcional)* — Lo redacta un modelo de lenguaje en tu propio equipo.
- **Multi-fuente** — Captura micrófonos y audio del sistema simultáneamente, con una etiqueta por fuente.
- **Transcripción de vídeo y audio** — Sube cualquier archivo `.mp4` o `.mp3` y obtén una transcripción con timestamps `[HH:MM:SS]` y, opcionalmente, con el hablante identificado.
- **Aceleración por GPU** — Vulkan (cualquier tarjeta con su controlador), CUDA, ROCm, oneAPI o Metal; si no hay GPU, CPU.
- **Configuración de idioma** — Especifica el idioma original o activa la detección automática. Traducción al inglés integrada (función nativa de Whisper).
- **Descarga automática de modelos** — Los de Whisper y el de voces se descargan la primera vez que se usan.
- **Exportación a Markdown** — Las minutas se guardan automáticamente con fecha, hora y nombre de los hablantes.

---

## 🚀 Instalación

Los instaladores están pensados para un equipo recién estrenado: no hay que instalar nada antes. Detectan la tarjeta gráfica, prueban las variantes del programa de más a menos rápida y se quedan con la primera que arranca. También instalan ffmpeg.

### 🪟 Windows

Descarga **`Install-Transcriptor.exe`** de la [página de Releases](../../releases) y ejecútalo. No necesita permisos de administrador.

> Si Windows lo bloquea: *Más información → Ejecutar de todos modos* (el archivo no tiene firma de código).

Alternativa en consola: descarga `Install.bat` y haz doble clic.

### 🐧 Linux / 🍎 macOS

```bash
curl -fsSL https://github.com/Victor-agullo/Minutero/releases/latest/download/install.sh | bash
```

En Linux pide permisos de administrador para instalar las bibliotecas del sistema (apt, dnf, pacman o zypper). Necesita glibc 2.35 o posterior; en sistemas más antiguos el instalador ofrece compilar el programa.

Opciones, añadidas con `| bash -s -- OPCIÓN`:

| Opción | Efecto |
|---|---|
| `--yes` | No pregunta nada |
| `--variant cpu` | Fuerza una variante: `cpu`, `vulkan`, `cuda`, `rocm`, `intel` |
| `--from-source` | Compila en lugar de descargar (instala Rust y lo necesario) |
| `--uninstall` | Desinstala y conserva los modelos (borra las huellas de voz) |

### Dónde guarda las cosas

| | Modelos | Minutas |
|---|---|---|
| Linux | `~/.local/share/transcriptor/models` | `~/Minutas` |
| Windows | `%LOCALAPPDATA%\Transcriptor\models` | `Minutas`, en tu carpeta de usuario |
| macOS | `~/Library/Application Support/Transcriptor/models` | `~/Minutas` |

Si lo ejecutas desde una carpeta que ya contiene `models/` o `minutas/` (por ejemplo, el código fuente), usa esas.

La carpeta de los modelos se puede cambiar en **⚙️ Configuración → Carpeta de los modelos**, por ejemplo a otro disco. Ahí se descargan y se buscan todos, y un botón mueve los que ya tuvieras. Los ajustes, las huellas de voz y el motor de resúmenes (unos 100 MB) se quedan en la carpeta de datos del programa.

La variable `MINUTERO_HOME` permite cambiar la carpeta de datos completa.

---

### Compilar desde el código fuente

```bash
git clone https://github.com/Victor-agullo/Minutero
cd Minutero
bash install.sh --from-source        # instala también las dependencias
```

O a mano: `cargo build --release`, añadiendo `--features vulkan`, `cuda`, `rocm`, `intel` o `metal` para usar la GPU.

| Plataforma | Paquetes necesarios |
|---|---|
| Linux | `build-essential cmake pkg-config libclang-dev` (y `libasound2-dev` para los tests) |
| Windows | [Rust](https://rustup.rs/), Visual Studio Build Tools (C++), [LLVM](https://releases.llvm.org/), CMake |
| macOS | Xcode Command Line Tools, `brew install cmake` |

Vulkan necesita además el [SDK de Vulkan](https://vulkan.lunarg.com/).

---

## 🔊 Capturar el audio del sistema

- **Linux y Windows**: elige tus altavoces como fuente de **Salida**. No hay que configurar nada.
- **macOS 14.6 o posterior**: igual; la primera vez pide permiso.
- **macOS anterior**: instala [BlackHole](https://github.com/ExistentialAudio/BlackHole) y añádelo como fuente de **Entrada**.

---

## 🗣️ Identificación de hablantes

Actívala en **⚙️ Configuración**. La primera vez descarga el modelo de voces (~115 MB).

- **Si sabes cuántas personas hablan, usa «Nº manual»**: es lo más fiable. En vivo funciona como máximo, porque puede que aún no hayan hablado todas.
- En **Auto**, el umbral recomendado es 0,35. Súbelo si junta a dos personas; bájalo si divide a una en dos.
- **En vivo**, los hablantes se corrigen solos en las líneas ya escritas a medida que se oye más voz. Las primeras frases pueden cambiar de etiqueta.
- Una intervención de menos de medio segundo («sí») puede quedarse sin hablante, y no se intenta adivinar quién es alguien que solo habla encima de otros.
- **Cuando dos personas hablan a la vez** se marcan las dos, pero Whisper solo transcribe lo que entiende de la mezcla, normalmente la voz más fuerte. En las pruebas detecta en torno a 3 de cada 4 solapes de un segundo o más.

---

## 🔒 Recuerdo de voces

Desactivado por defecto. Se activa en **⚙️ Configuración** y necesita la identificación de hablantes.

- Solo se guardan las voces a las que **pones nombre**, con unos segundos de voz como mínimo. Nunca se guarda audio: solo una huella numérica.
- Una huella se borra sola si no se vuelve a oír esa voz en los días que elijas, **7 como máximo**. Se comprueba al abrir el programa y cada hora. Con el programa cerrado, una huella caducada sigue cifrada en el disco hasta que lo abras, y nunca llega a usarse.
- Cada huella (con su nombre) está cifrada con XChaCha20-Poly1305 y una clave propia. Las claves están en el almacén de credenciales del sistema: GNOME Keyring o KWallet, Administrador de credenciales de Windows o Llavero de macOS. Al borrar una huella se destruye su clave, así que las copias antiguas del archivo quedan ilegibles.
- Para usarlas, el **sistema pide tu contraseña** (o el método que tengas configurado, como Windows Hello). Tras 10 minutos sin uso se bloquean de nuevo.
- El botón junto al cuadro de texto borra **todas** las huellas si está vacío, o **solo la de esa persona** si escribes su nombre. Borrar todo no pide contraseña.
- Al desinstalar el programa se borran todas.

**Hasta dónde protege.** Impide leer las huellas a otros usuarios del equipo, a quien copie el disco y a quien use el programa sin saber la contraseña. No protege de un programa malicioso que se ejecute con tu usuario y la sesión abierta: ese programa podría pedir las claves al almacén del sistema.

> Una huella de voz es un dato biométrico (categoría especial en el RGPD). Informa a las personas y pide su consentimiento antes de activarlo.

---

## 🧠 Resumen con acuerdos y tareas

Desactivado por defecto. Al activarlo en **⚙️ Configuración** se añade al final de la minuta un resumen con los acuerdos, las tareas y lo que quedó pendiente. Es una **descarga en local**: el texto no sale de tu equipo.

| Modelo | Disco | RAM mientras redacta |
|---|---|---|
| Qwen 3.5 4B (recomendado) | 2,9 GB | ~3,5 GB |
| Qwen 3.5 2B (ligero, menos fiable) | 1,4 GB | ~1,7 GB |

- **En paralelo** (por defecto): resume mientras transcribe. Su RAM se suma a la de Whisper. Usa solo el procesador, con prioridad baja, para no frenar la transcripción.
- **En serie**: espera a que termine la transcripción y se libere la RAM de Whisper. Es la opción para equipos justos de memoria. Si empiezas otra transcripción, el resumen le cede el sitio y se retoma después.

El modelo solo está en memoria mientras redacta. **Revisa siempre el resultado**: puede atribuir mal una tarea o dar por acordado algo que solo se propuso. No disponible en Mac con procesador Intel.

---

## 📖 Guía de uso

### Transcripción en tiempo real

1. Ve a **⚙️ Configuración**
2. Añade fuentes con **➕ Entrada** (micrófono) o **➕ Salida** (audio del sistema/loopback)
3. Configura idioma y, si tienes el modelo, activa la **diarización**
4. Asigna nombres a los interlocutores (puedes cambiarlos después)
5. Vuelve a **🎙 Transcripción**, elige modelo y pulsa **▶ Iniciar Captura**
6. Al detener, termina de transcribir lo que quedaba y guarda la minuta

El texto aparece en cada pausa del que habla (como mucho, cada 15 segundos). Si el equipo no da abasto, la aplicación avisa del retraso: elige un modelo más pequeño.

### Transcripción de vídeo y audio

1. Ve a **🎬 Vídeo**
2. Selecciona un archivo y, opcionalmente, activa la diarización y elige cuántos hablantes esperas
3. Pulsa **▶ Transcribir**
4. El resultado aparece con timestamps `[HH:MM:SS]` y se guarda automáticamente

> La primera ejecución descarga el modelo elegido: de ~490 MB (`small`) a ~3,1 GB (`large-v3`). El recomendado, `large-v3-turbo`, ocupa ~1,6 GB, pero no está entrenado para traducir: para eso usa `medium` o `large-v3`.

---

## 📂 Estructura del proyecto

| Archivo | Descripción |
|---|---|
| `src/main.rs` | Punto de entrada y ventana |
| `src/ui.rs` | Interfaz gráfica (`egui`) |
| `src/audio.rs` | Transcripción en vivo |
| `src/video.rs` | Transcripción de archivos |
| `src/segmenter.rs` | Corte del audio por pausas, sin solapamiento |
| `src/asr.rs` | Whisper: texto con el tiempo de cada palabra |
| `src/diarize.rs` | Voces: vectores, agrupación y reparto del texto por hablante |
| `src/overlap.rs` | Voces superpuestas |
| `src/voiceprints.rs`, `src/voice_memory.rs` | Huellas de voz: cifrado, caducidad y uso |
| `src/summary.rs`, `src/llm.rs` | Resumen y modelo de lenguaje local |
| `src/turns.rs` | Reparto de la memoria entre Whisper y el resumen |
| `src/settings.rs` | Ajustes que se conservan |
| `src/capture*.rs`, `src/system_audio.rs` | Captura por plataforma |
| `src/resample.rs` | Conversión a 16 kHz mono |
| `src/models.rs`, `src/paths.rs` | Descarga de modelos y carpetas |
| `install.sh`, `install.ps1` | Instaladores |
| `installer.iss`, `Install.bat` | Envoltorios de `install.ps1` para Windows |

## 🧪 Pruebas

```bash
cargo test --lib                                          # rápidas, sin red ni tarjeta de sonido (requieren ffmpeg)
cargo test --release -- --include-ignored                 # todas, con los modelos reales (descarga ~190 MB)
cargo llvm-cov --show-missing-lines -- --include-ignored  # cobertura de líneas
```

---

## 🤝 Contribuciones

Son especialmente bienvenidas las contribuciones en estas áreas:

- Separación de voces superpuestas (hoy se marcan, pero no se transcriben por separado)
- Compatibilidad con Windows y macOS (captura, instalación, rutas)
- Soporte para modelos Whisper adicionales o cuantizados
- Detección de voz más robusta en ambientes ruidosos

```bash
git fork
git checkout -b feature/mi-mejora
git commit -m 'Descripción clara del cambio'
git push origin feature/mi-mejora
# → Abre un Pull Request
```

---

## 📄 Licencia

GPL-3.0 — consulta el archivo `LICENSE` para más detalles.

> Este software usa `whisper.cpp` a través de los bindings `whisper-rs`, `llama.cpp` (MIT) con modelos Qwen 3.5 (Apache 2.0) para los resúmenes, [pyannote segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0) (MIT) para las voces superpuestas y el modelo de embeddings de voz de [Wespeaker](https://github.com/wenet-e2e/wespeaker). Los modelos se descargan de HuggingFace y están sujetos a sus propias licencias.