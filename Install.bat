@echo off
rem Instalador en consola de Transcriptor: doble clic.
rem Ejecuta install.ps1 (el que este al lado o, si no, el de la ultima version).
setlocal
set "PS1=%~dp0install.ps1"
if not exist "%PS1%" (
    set "PS1=%TEMP%\transcriptor-install.ps1"
    powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = 'Tls12'; Invoke-WebRequest -UseBasicParsing 'https://github.com/Victor-agullo/Minutero/releases/latest/download/install.ps1' -OutFile $env:TEMP\transcriptor-install.ps1"
    if errorlevel 1 (
        echo No se pudo descargar install.ps1: la ultima version publicada no lo incluye o no hay conexion.
        pause
        exit /b 1
    )
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PS1%" %*
if errorlevel 1 echo La instalacion ha fallado. Revisa los mensajes anteriores.
pause
endlocal
