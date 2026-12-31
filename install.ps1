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
    [switch]$NoShortcut,
    # Tambien suyo: sin esto la ventana se cierra antes de poder leer el error.
    [switch]$PauseOnError
)

$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# Proxy de empresa: se usan las credenciales de la sesion.
if ([Net.WebRequest]::DefaultWebProxy) {
    [Net.WebRequest]::DefaultWebProxy.Credentials = [Net.CredentialCache]::DefaultCredentials
}

function Write-Step([string]$Message) { Write-Host "`n[*] $Message" -ForegroundColor Cyan }
function Write-OK([string]$Message)   { Write-Host "    [OK] $Message" -ForegroundColor Green }
function Write-Warn([string]$Message) { Write-Host "    [!]  $Message" -ForegroundColor Yellow }

$FfmpegUrl = 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'

# Descarga con reintentos. Devuelve '' si va bien o el motivo del fallo; 'no publicado' si
# el servidor responde que el archivo no existe (reintentar no serviria de nada).
function Get-RemoteFile([string]$Uri, [string]$OutFile) {
    $reason = ''
    foreach ($attempt in 1..3) {
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $OutFile
            return ''
        } catch {
            $reason = $_.Exception.Message
            $response = $_.Exception.PSObject.Properties['Response']
            if ($response -and $response.Value -and [int]$response.Value.StatusCode -eq 404) { return 'no publicado' }
            if ($attempt -lt 3) { Start-Sleep -Seconds (3 * $attempt) }
        }
    }
    return $reason
}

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
# cuando falta una DLL, que dejaria el instalador esperando. Devuelve '' o el motivo.
function Test-Program([string]$Exe) {
    try {
        Add-Type -Namespace Transcriptor -Name Native -ErrorAction SilentlyContinue `
            -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetErrorMode(uint mode);'
        [void][Transcriptor.Native]::SetErrorMode(0x8003)
    } catch { Write-Verbose 'SetErrorMode no disponible' }
    try {
        $process = Start-Process -FilePath $Exe -ArgumentList '--version' -PassThru -WindowStyle Hidden
        # Sin pedir antes el Handle, Windows PowerShell 5.1 deja ExitCode vacio.
        $null = $process.Handle
        if (-not $process.WaitForExit(30000)) { $process.Kill(); return 'no responde' }
        switch ($process.ExitCode) {
            0           { return '' }
            -1073741515 { return 'falta una DLL o el controlador de la tarjeta grafica' }
            -1073741795 { return 'el procesador es demasiado antiguo' }
            default     { return 'termina con el codigo 0x{0:X8}' -f $process.ExitCode }
        }
    } catch { return $_.Exception.Message }
}

function Install-Program([string]$Temp) {
    $published = $false
    foreach ($name in Get-Candidates) {
        Write-Step "Descargando la variante '$name'..."
        $zip = Join-Path $Temp "$name.zip"
        $dir = Join-Path $Temp $name
        $url = "$BaseUrl/transcriptor-windows-x86_64-$name.zip"
        $problem = Get-RemoteFile $url $zip
        if ($problem -ne 'no publicado') { $published = $true }
        if ($problem) {
            Write-Warn "No disponible ($problem): $url"
            continue
        }
        try { Expand-Archive -Path $zip -DestinationPath $dir -Force }
        catch {
            Write-Warn "No se pudo descomprimir: $($_.Exception.Message)"
            continue
        }
        $problem = Test-Program (Join-Path $dir 'transcriptor.exe')
        if (-not $problem) {
            New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
            Copy-Item -Path (Join-Path $dir '*') -Destination $InstallDir -Recurse -Force
            Write-OK "Variante '$name' instalada en $InstallDir"
            return
        }
        Write-Warn "La variante '$name' no funciona en este equipo: $problem."
    }
    if (-not $published) {
        throw "La ultima version publicada no incluye el programa para Windows. No es un problema de este equipo ni de la conexion: hay que publicar una version completa. Buscado en: $BaseUrl"
    }
    throw 'No se pudo instalar ninguna variante. Los motivos estan en los avisos anteriores.'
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
        $problem = Get-RemoteFile $FfmpegUrl $zip
        if ($problem) { throw $problem }
        Expand-Archive -Path $zip -DestinationPath $dir -Force
        $exe = Get-ChildItem -Path $dir -Recurse -Filter 'ffmpeg.exe' | Select-Object -First 1
        Copy-Item -Path $exe.FullName -Destination $target -Force
        Write-OK 'ffmpeg instalado'
    } catch {
        Write-Warn "No se pudo instalar ffmpeg ($($_.Exception.Message))."
        Write-Warn 'La captura en vivo funcionara, pero no la transcripcion de archivos. Vuelve a ejecutar el instalador para reintentarlo.'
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
    if ($PauseOnError) { [void](Read-Host '    Pulsa Intro para cerrar') }
    exit 1
} finally {
    Remove-Item -Path $temp -Recurse -Force -ErrorAction SilentlyContinue
}
