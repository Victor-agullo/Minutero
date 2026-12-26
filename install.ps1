# ============================================================
#  Transcriptor - Instalador para Windows 10/11 (64 bits)
#
#  No necesita permisos de administrador ni nada preinstalado:
#  descarga la variante adecuada para la tarjeta grafica,
#  comprueba que arranca y, si no, pasa a la siguiente.
#  Tambien instala ffmpeg junto al programa.
#
#  IMPORTANTE: mantener este archivo en ASCII. Windows PowerShell 5.1
#  lee los scripts sin BOM con la pagina de codigos local y los
#  caracteres especiales salen (o se interpretan) mal.
# ============================================================

param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Transcriptor'),
    [ValidateSet('', 'cuda', 'vulkan', 'cpu')]
    [string]$Variant = '',
    [string]$BaseUrl = 'https://github.com/Victor-agullo/Minutero/releases/latest/download',
    # Lo usa Install-Transcriptor.exe, que crea sus propios accesos directos.
    [switch]$NoShortcut
)

$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Write-Step([string]$Message) { Write-Host "`n[*] $Message" -ForegroundColor Cyan }
function Write-OK([string]$Message)   { Write-Host "    [OK] $Message" -ForegroundColor Green }
function Write-Warn([string]$Message) { Write-Host "    [!]  $Message" -ForegroundColor Yellow }

$FfmpegUrl = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'

# Variantes de mas a menos rapida segun la tarjeta grafica.
function Get-Candidates {
    if ($Variant) { return @($Variant) }
    $names = ''
    try { $names = (Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join ' ' }
    catch { Write-Warn 'No se pudo consultar la tarjeta grafica.' }
    if ($names) { Write-Host "    Grafica: $names" }

    $list = @()
    if ($names -match 'nvidia|geforce|quadro|tesla') { $list += 'cuda' }
    # vulkan-1.dll lo instala el controlador de cualquier grafica moderna.
    if (Test-Path (Join-Path $env:SystemRoot 'System32\vulkan-1.dll')) { $list += 'vulkan' }
    return $list + 'cpu'
}

# Arranca el programa con --version. Evita el cuadro de dialogo de Windows
# cuando falta una DLL, que dejaria el instalador esperando.
function Test-Program([string]$Exe) {
    try {
        Add-Type -Namespace Transcriptor -Name Native -ErrorAction SilentlyContinue `
            -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetErrorMode(uint mode);'
        [void][Transcriptor.Native]::SetErrorMode(0x8003)
    } catch { Write-Verbose 'SetErrorMode no disponible' }
    try {
        $process = Start-Process -FilePath $Exe -ArgumentList '--version' -PassThru -WindowStyle Hidden
        if (-not $process.WaitForExit(30000)) { $process.Kill(); return $false }
        return $process.ExitCode -eq 0
    } catch { return $false }
}

function Install-Program([string]$Temp) {
    foreach ($name in Get-Candidates) {
        Write-Step "Descargando la variante '$name'..."
        $zip = Join-Path $Temp "$name.zip"
        $dir = Join-Path $Temp $name
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "$BaseUrl/transcriptor-windows-x86_64-$name.zip" -OutFile $zip
            Expand-Archive -Path $zip -DestinationPath $dir -Force
        } catch {
            Write-Warn "No disponible: $($_.Exception.Message)"
            continue
        }
        if (Test-Program (Join-Path $dir 'transcriptor.exe')) {
            New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
            Copy-Item -Path (Join-Path $dir '*') -Destination $InstallDir -Recurse -Force
            Write-OK "Variante '$name' instalada en $InstallDir"
            return
        }
        Write-Warn "La variante '$name' no funciona en este equipo."
    }
    throw 'No se pudo instalar ninguna variante. Comprueba la conexion a internet.'
}

function Install-Ffmpeg([string]$Temp) {
    $target = Join-Path $InstallDir 'ffmpeg.exe'
    if ((Test-Path $target) -or (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
        Write-OK 'ffmpeg disponible'
        return
    }
    Write-Step 'Descargando ffmpeg (unos 200 MB)...'
    try {
        $zip = Join-Path $Temp 'ffmpeg.zip'
        $dir = Join-Path $Temp 'ffmpeg'
        Invoke-WebRequest -UseBasicParsing -Uri $FfmpegUrl -OutFile $zip
        Expand-Archive -Path $zip -DestinationPath $dir -Force
        $exe = Get-ChildItem -Path $dir -Recurse -Filter 'ffmpeg.exe' | Select-Object -First 1
        Copy-Item -Path $exe.FullName -Destination $target -Force
        Write-OK 'ffmpeg instalado'
    } catch {
        Write-Warn 'No se pudo instalar ffmpeg: la captura en vivo funcionara, pero no la transcripcion de archivos. Vuelve a ejecutar el instalador para reintentarlo.'
    }
}

function Add-Shortcut {
    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in 'Desktop', 'Programs') {
        $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($folder)) 'Transcriptor.lnk'))
        $link.TargetPath       = Join-Path $InstallDir 'transcriptor.exe'
        $link.WorkingDirectory = $InstallDir
        $link.Save()
    }
    Write-OK 'Accesos directos en el escritorio y en el menu Inicio'
}

Write-Host 'Transcriptor - Instalador para Windows'
$temp = Join-Path ([IO.Path]::GetTempPath()) ('transcriptor-' + [Guid]::NewGuid().ToString('N'))
try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'Se necesita Windows de 64 bits.' }
    New-Item -ItemType Directory -Path $temp | Out-Null
    Install-Program $temp
    Install-Ffmpeg $temp
    if (-not $NoShortcut) { Add-Shortcut }
    Write-Step 'Instalacion completada'
    Write-OK 'La primera transcripcion descarga los modelos (1,6 GB).'
} catch {
    Write-Host "    [X]  $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Remove-Item -Path $temp -Recurse -Force -ErrorAction SilentlyContinue
}
