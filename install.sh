#!/usr/bin/env bash
# ============================================================
#  Transcriptor - Instalador para Linux y macOS
#
#  Pensado para un equipo recien instalado: pone las bibliotecas
#  del sistema, ffmpeg y la variante del programa que funcione
#  en el hardware. Si no hay binario para el equipo, lo compila.
#
#    curl -fsSL https://github.com/Victor-agullo/Minutero/releases/latest/download/install.sh | bash
#
#  Opciones (con la tuberia: ... | bash -s -- --yes):
#    --yes            no preguntar nada
#    --variant NOMBRE cpu | vulkan | cuda | rocm | intel | metal
#    --from-source    compilar en lugar de descargar
#    --uninstall      desinstalar (conserva modelos y minutas)
# ============================================================

set -euo pipefail

REPO="Victor-agullo/Minutero"
BASE_URL="${TRANSCRIPTOR_BASE_URL:-https://github.com/$REPO/releases/latest/download}"
APP="transcriptor"

if [[ -t 1 ]]; then
    CYAN=$'\033[0;36m'; GREEN=$'\033[0;32m'; YELLOW=$'\033[1;33m'; RED=$'\033[0;31m'; NC=$'\033[0m'
else
    CYAN=""; GREEN=""; YELLOW=""; RED=""; NC=""
fi
step() { printf '\n%s[*] %s%s\n' "$CYAN" "$*" "$NC"; }
ok()   { printf '    %s[OK]%s %s\n' "$GREEN" "$NC" "$*"; }
warn() { printf '    %s[!]%s  %s\n' "$YELLOW" "$NC" "$*" >&2; }
fail() { printf '    %s[X]%s  %s\n' "$RED" "$NC" "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

ASSUME_YES=false; VARIANT=""; FROM_SOURCE=false; UNINSTALL=false

# Pregunta si/no. Lee del terminal y no de la entrada estandar: con
# `curl | bash` la entrada estandar es el propio script.
confirm() {
    local answer=""
    if [[ "$ASSUME_YES" == true ]] || ! { : </dev/tty; } 2>/dev/null; then return 0; fi
    read -rp "    $1 [S/n]: " answer </dev/tty || return 0
    [[ ! "$answer" =~ ^[nN] ]]
}

download() { # url destino
    if have curl; then curl -fL --retry 3 --progress-bar -o "$2" "$1"
    elif have wget; then wget -q --tries=3 -O "$2" "$1"
    else fail "Se necesita curl o wget."; fi
}

as_root() {
    if [[ "$(id -u)" == 0 ]]; then "$@"
    elif have sudo; then sudo "$@"
    else warn "Se necesitan permisos de administrador y no hay sudo: $*"; return 1; fi
}

# -- Rutas ----------------------------------------------------
detect_platform() {
    case "$(uname -m)" in
        x86_64|amd64)  ARCH="x86_64" ;;
        aarch64|arm64) ARCH="aarch64" ;;
        *) fail "Arquitectura '$(uname -m)' no soportada." ;;
    esac
    BIN_DIR="$HOME/.local/bin"
    case "$(uname -s)" in
        Linux)
            PLATFORM="linux"
            DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/transcriptor"
            BINARY="$DATA_DIR/$APP"
            DESKTOP="${XDG_DATA_HOME:-$HOME/.local/share}/applications/transcriptor.desktop" ;;
        Darwin)
            PLATFORM="macos"
            DATA_DIR="$HOME/Library/Application Support/Transcriptor"
            APP_BUNDLE="$HOME/Applications/Transcriptor.app"
            BINARY="$APP_BUNDLE/Contents/MacOS/$APP" ;;
        *) fail "Sistema '$(uname -s)' no soportado." ;;
    esac
}

# Permiso con el que Linux pide la contrasena para leer las huellas de voz.
POLKIT_FILE="/usr/share/polkit-1/actions/io.github.victor-agullo.transcriptor.policy"

install_polkit_policy() {
    if [[ ! -d "$(dirname "$POLKIT_FILE")" ]]; then
        warn "Este sistema no tiene polkit: el recuerdo de voces no estara disponible."; return
    fi
    "$BINARY" --polkit-policy > "$TMP/policy" 2>/dev/null || return 0
    if cmp -s "$TMP/policy" "$POLKIT_FILE"; then return; fi
    if as_root install -m 644 "$TMP/policy" "$POLKIT_FILE"; then
        ok "Permiso para proteger las huellas de voz con la contrasena del sistema"
    else
        warn "Sin este permiso no se podra activar el recuerdo de voces. Vuelve a ejecutar el instalador para reintentarlo."
    fi
}

uninstall() {
    # Las huellas de voz son datos biometricos: no se conservan.
    if [[ -x "$BINARY" ]]; then "$BINARY" --forget-voices 2>/dev/null || true; fi
    rm -f "$DATA_DIR/voces.cifrado"
    if [[ "$PLATFORM" == linux && -f "$POLKIT_FILE" ]]; then as_root rm -f "$POLKIT_FILE" || true; fi
    rm -f "$BIN_DIR/$APP"
    if [[ "$PLATFORM" == linux ]]; then
        rm -f "$BINARY" "$DATA_DIR"/lib*.so* "$DESKTOP"
    else
        rm -rf "$APP_BUNDLE"
    fi
    rm -rf "${DATA_DIR:?}/bin"
    ok "Desinstalado. Se conservan los modelos en: $DATA_DIR/models"
}

# -- Bibliotecas del sistema ----------------------------------
# Cada paquete se instala por separado si el lote falla: los nombres cambian
# entre versiones de una misma distribucion.
install_packages() { # orden... -- paquetes...
    local cmd=() p
    while [[ "$1" != "--" ]]; do cmd+=("$1"); shift; done
    shift
    as_root "${cmd[@]}" "$@" && return 0
    for p in "$@"; do as_root "${cmd[@]}" "$p" || warn "No se pudo instalar $p"; done
}

system_packages() { # run|build
    local list=()
    if have apt-get; then
        as_root apt-get update -qq || warn "apt-get update ha fallado"
        list=(ca-certificates curl xz-utils pulseaudio-utils libxkbcommon0 libxkbcommon-x11-0
              libgl1 libegl1 libwayland-client0 libx11-xcb1 libxcursor1 libxi6 libxrandr2
              libvulkan1 mesa-vulkan-drivers libgomp1 openssl ffmpeg)
        [[ "$1" == build ]] && list+=(build-essential cmake pkg-config libclang-dev)
        install_packages env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends -- "${list[@]}"
    elif have dnf; then
        list=(ca-certificates curl xz tar pulseaudio-utils libxkbcommon libxkbcommon-x11
              mesa-libGL mesa-libEGL libwayland-client libX11-xcb libXcursor libXi libXrandr
              vulkan-loader mesa-vulkan-drivers libgomp openssl-libs)
        have ffmpeg || list+=(ffmpeg-free)
        [[ "$1" == build ]] && list+=(gcc-c++ make cmake pkgconf clang-devel)
        install_packages dnf install -y -q -- "${list[@]}"
    elif have pacman; then
        list=(ca-certificates curl xz tar libpulse libxkbcommon libxkbcommon-x11 libglvnd
              libxcursor libxi libxrandr vulkan-icd-loader openssl gcc-libs ffmpeg)
        [[ "$1" == build ]] && list+=(base-devel cmake clang)
        install_packages pacman -Sy --needed --noconfirm -- "${list[@]}"
    elif have zypper; then
        list=(ca-certificates curl xz tar pulseaudio-utils libxkbcommon0 libxkbcommon-x11-0
              Mesa-libGL1 Mesa-libEGL1 libXcursor1 libXi6 libXrandr2 libvulkan1 libgomp1 openssl ffmpeg)
        [[ "$1" == build ]] && list+=(gcc-c++ make cmake pkg-config clang-devel)
        install_packages zypper --non-interactive install -- "${list[@]}"
    else
        warn "Gestor de paquetes no reconocido. Instala ffmpeg, pulseaudio-utils y libxkbcommon."
    fi
}

# Copia propia de ffmpeg, sin permisos de administrador.
install_ffmpeg() {
    if have ffmpeg || [[ -x "$DATA_DIR/bin/ffmpeg" ]]; then ok "ffmpeg disponible"; return; fi
    local url found
    if [[ "$PLATFORM" == macos ]]; then
        local a=amd64; [[ "$ARCH" == aarch64 ]] && a=arm64
        url="https://ffmpeg.martin-riedl.de/redirect/latest/macos/$a/release/ffmpeg.zip"
    else
        local a=linux64; [[ "$ARCH" == aarch64 ]] && a=linuxarm64
        url="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-$a-gpl.tar.xz"
    fi
    mkdir -p "$TMP/ffmpeg" "$DATA_DIR/bin"
    if download "$url" "$TMP/ffmpeg.pkg" &&
        if [[ "$PLATFORM" == macos ]]; then unzip -q "$TMP/ffmpeg.pkg" -d "$TMP/ffmpeg"
        else tar -xJf "$TMP/ffmpeg.pkg" -C "$TMP/ffmpeg"; fi; then
        found="$(find "$TMP/ffmpeg" -type f -name ffmpeg | head -n 1)"
        if [[ -n "$found" ]]; then
            install -m 755 "$found" "$DATA_DIR/bin/ffmpeg"
            ok "ffmpeg instalado en $DATA_DIR/bin"
            return
        fi
    fi
    warn "No se pudo instalar ffmpeg: la captura en vivo funcionara, pero no la transcripcion de archivos. Vuelve a ejecutar el instalador para reintentarlo."
}

# -- Variante segun el hardware -------------------------------
has_library() { ldconfig -p 2>/dev/null | grep -F "$1" >/dev/null; }

# Lista de variantes de mas a menos rapida; se instala la primera que arranque.
candidates() {
    if [[ -n "$VARIANT" ]]; then echo "$VARIANT"; return; fi
    if [[ "$PLATFORM" == macos ]]; then
        if [[ "$ARCH" == aarch64 ]]; then echo metal; else echo cpu; fi
        return
    fi
    if [[ "$ARCH" == aarch64 ]]; then echo cpu; return; fi
    local vendors list=()
    vendors="$(cat /sys/class/drm/card*/device/vendor 2>/dev/null || true)"
    if [[ "$vendors" == *0x10de* ]] && has_library libcublas.so.12; then list+=(cuda); fi
    if [[ "$vendors" == *0x1002* ]] && { has_library libhipblas.so || [[ -d /opt/rocm/lib ]]; }; then list+=(rocm); fi
    if [[ "$vendors" == *0x8086* && -d /opt/intel/oneapi ]]; then list+=(intel); fi
    if [[ "$vendors" =~ 0x(10de|1002|8086) ]]; then list+=(vulkan); fi
    list+=(cpu)
    echo "${list[@]}"
}

artifact() {
    if [[ "$PLATFORM" == macos ]]; then
        if [[ "$ARCH" == aarch64 ]]; then echo "transcriptor-macos-apple-silicon-metal"; else echo "transcriptor-macos-intel-cpu"; fi
    else
        echo "transcriptor-linux-$ARCH-$1"
    fi
}

install_prebuilt() {
    local v dir
    for v in $(candidates); do
        dir="$TMP/$v"; mkdir -p "$dir"
        step "Descargando la variante '$v'..."
        if ! download "$BASE_URL/$(artifact "$v").tar.gz" "$dir.tar.gz"; then
            warn "No disponible: $(artifact "$v")"; continue
        fi
        tar -xzf "$dir.tar.gz" -C "$dir"
        # Se comprueba que arranca en este equipo antes de darla por buena.
        if "$dir/$APP" --version >/dev/null 2>"$dir.log"; then
            place_files "$dir"; INSTALLED_VARIANT="$v"; return 0
        fi
        warn "La variante '$v' no funciona en este equipo: $(head -n 1 "$dir.log")"
    done
    return 1
}

place_files() { # directorio con el binario y, si hace falta, sus bibliotecas
    mkdir -p "$(dirname "$BINARY")" "$DATA_DIR/models" "$BIN_DIR"
    # `install` crea un archivo nuevo: permite actualizar con el programa abierto.
    install -m 755 "$1/$APP" "$BINARY"
    local lib
    for lib in "$1"/*.so* "$1"/*.dylib; do
        if [[ -f "$lib" ]]; then install -m 755 "$lib" "$(dirname "$BINARY")/"; fi
    done
}

# -- Compilacion desde el codigo ------------------------------
install_from_source() {
    step "Compilando desde el codigo fuente (puede tardar 10-20 minutos)..."
    local src here features=() v="${VARIANT:-}"
    if [[ "$PLATFORM" == linux ]]; then
        system_packages build
    else
        if ! xcode-select -p >/dev/null 2>&1; then
            xcode-select --install || true
            fail "Acepta la instalacion de las herramientas de Apple y vuelve a ejecutar este instalador."
        fi
        if ! have cmake; then
            have brew || fail "Para compilar en macOS instala antes Homebrew (https://brew.sh)."
            brew install cmake
        fi
        [[ -z "$v" && "$ARCH" == aarch64 ]] && v=metal
    fi
    if ! have cargo && [[ ! -x "$HOME/.cargo/bin/cargo" ]]; then
        download https://sh.rustup.rs "$TMP/rustup.sh"
        sh "$TMP/rustup.sh" -y --profile minimal
    fi
    export PATH="$HOME/.cargo/bin:$PATH"

    here="$(cd "$(dirname "${BASH_SOURCE[0]:-.}")" && pwd)"
    if [[ -f "$here/Cargo.toml" && -f "$here/src/ui.rs" ]]; then
        src="$here"
    else
        src="$TMP/src"; mkdir -p "$src"
        download "https://github.com/$REPO/archive/HEAD.tar.gz" "$TMP/src.tar.gz"
        tar -xzf "$TMP/src.tar.gz" -C "$src" --strip-components=1
    fi
    if [[ -n "$v" && "$v" != cpu ]]; then features=(--features "$v"); fi
    (cd "$src" && CARGO_TARGET_DIR="$TMP/target" cargo build --release --locked ${features[@]+"${features[@]}"})
    mkdir -p "$TMP/built"
    cp "$TMP/target/release/$APP" "$TMP/built/"
    "$TMP/built/$APP" --version >/dev/null || fail "El programa compilado no arranca."
    place_files "$TMP/built"; INSTALLED_VARIANT="${v:-cpu} (compilada)"
}

# -- Accesos --------------------------------------------------
add_to_path() {
    ln -sf "$BINARY" "$BIN_DIR/$APP"
    [[ ":$PATH:" == *":$BIN_DIR:"* ]] && return
    local rc rcs=("$HOME/.profile")
    [[ -f "$HOME/.bashrc" ]] && rcs+=("$HOME/.bashrc")
    [[ "$PLATFORM" == macos || -f "$HOME/.zshrc" ]] && rcs+=("$HOME/.zshrc")
    for rc in "${rcs[@]}"; do
        if ! grep -qsF "# Transcriptor" "$rc"; then
            # shellcheck disable=SC2016  # $HOME y $PATH se expanden al abrir el terminal
            printf '\n# Transcriptor\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$rc"
        fi
    done
    warn "Abre un terminal nuevo para poder usar la orden '$APP'."
}

linux_launcher() {
    mkdir -p "$(dirname "$DESKTOP")"
    cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Name=Transcriptor
Comment=Transcripcion local con identificacion de hablantes
Exec="$BINARY"
Icon=audio-input-microphone
Terminal=false
Categories=AudioVideo;Audio;
EOF
    ok "Acceso en el menu de aplicaciones"
}

# macOS solo concede el microfono a aplicaciones que declaran para que lo usan.
macos_bundle() {
    cat > "$APP_BUNDLE/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Transcriptor</string>
  <key>CFBundleIdentifier</key><string>com.github.victor-agullo.transcriptor</string>
  <key>CFBundleExecutable</key><string>$APP</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>Para transcribir lo que se dice por el microfono.</string>
  <key>NSAudioCaptureUsageDescription</key><string>Para transcribir el audio que suena en el equipo.</string>
</dict></plist>
EOF
    codesign --force --deep --sign - "$APP_BUNDLE" || warn "No se pudo firmar la aplicacion."
    ok "Aplicacion en $APP_BUNDLE"
}

main() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --yes|-y) ASSUME_YES=true ;;
            --variant) VARIANT="${2:?falta el nombre de la variante}"; shift ;;
            --from-source) FROM_SOURCE=true ;;
            --uninstall) UNINSTALL=true ;;
            *) fail "Opcion desconocida: $1" ;;
        esac
        shift
    done

    printf '%s\n' "Transcriptor - Instalador para Linux y macOS"
    detect_platform
    if [[ "$UNINSTALL" == true ]]; then uninstall; return; fi
    ok "Sistema: $PLATFORM $ARCH"
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT

    if [[ "$PLATFORM" == linux ]]; then
        step "Bibliotecas del sistema..."
        if confirm "Instalar las bibliotecas necesarias (pide permisos de administrador)?"; then
            system_packages run
        fi
    fi

    if [[ "$FROM_SOURCE" == true ]]; then
        install_from_source
    elif ! install_prebuilt; then
        warn "No hay ningun binario que funcione en este equipo."
        confirm "Compilarlo desde el codigo fuente?" || fail "Instalacion cancelada."
        install_from_source
    fi

    step "Configurando..."
    if [[ "$PLATFORM" == macos ]]; then macos_bundle; else linux_launcher; fi
    install_ffmpeg
    add_to_path
    if [[ "$PLATFORM" == linux ]]; then install_polkit_policy; fi
    if [[ "$PLATFORM" == linux ]] && ! have parecord; then
        warn "Falta parecord (paquete pulseaudio-utils): no se podra capturar en vivo."
    fi

    step "Instalacion completada"
    ok "Variante: $INSTALLED_VARIANT"
    ok "Programa: $BINARY"
    ok "La primera transcripcion descarga los modelos (1,6 GB) en $DATA_DIR/models"
}

# Todo dentro de una funcion: si la descarga por tuberia se corta, no se ejecuta a medias.
main "$@"
