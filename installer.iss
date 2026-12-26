; ============================================================
;  Transcriptor - Asistente grafico para Windows
;  Compilar: ISCC.exe /DMyAppVersion=1.0.0 installer.iss
;
;  Incluye install.ps1 y lo ejecuta: la logica (deteccion de la
;  grafica, descarga, comprobacion y ffmpeg) esta solo alli.
; ============================================================

#ifndef MyAppVersion
  #define MyAppVersion "dev"
#endif
#ifndef Repo
  #define Repo "Victor-agullo/Minutero"
#endif

[Setup]
AppId={{9E7F8A3C-B2D4-4E8F-A1C3-7D5E2F9B0A8C}
AppName=Transcriptor
AppVersion={#MyAppVersion}
AppPublisher=Victor Agullo
AppPublisherURL=https://github.com/{#Repo}
AppSupportURL=https://github.com/{#Repo}/issues
DefaultDirName={localappdata}\Transcriptor
DisableProgramGroupPage=yes
OutputDir=.
OutputBaseFilename=Install-Transcriptor
Compression=lzma2
WizardStyle=modern
; No requiere administrador: instala en la carpeta del usuario
PrivilegesRequired=lowest
UninstallDisplayIcon={app}\transcriptor.exe

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "install.ps1"; DestDir: "{tmp}"; Flags: deleteafterinstall

[Icons]
Name: "{userdesktop}\Transcriptor"; Filename: "{app}\transcriptor.exe"; WorkingDir: "{app}"; Tasks: desktopicon
Name: "{userprograms}\Transcriptor"; Filename: "{app}\transcriptor.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\transcriptor.exe"; Description: "{cm:LaunchProgram,Transcriptor}"; Flags: nowait postinstall skipifsilent; Check: ProgramInstalled

[UninstallRun]
; Las huellas de voz son datos biometricos: no se conservan.
Filename: "{app}\transcriptor.exe"; Parameters: "--forget-voices"; Flags: runhidden; RunOnceId: "ForgetVoices"

[UninstallDelete]
; Se conservan los modelos descargados (models\)
Type: files; Name: "{app}\*.exe"
Type: files; Name: "{app}\*.dll"

[Code]
function ProgramInstalled: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\transcriptor.exe'));
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
  Params: String;
begin
  if CurStep <> ssPostInstall then
    Exit;
  WizardForm.StatusLabel.Caption := 'Descargando Transcriptor. Puede tardar varios minutos...';
  Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{tmp}\install.ps1') +
    '" -NoShortcut -BaseUrl "https://github.com/{#Repo}/releases/latest/download" -InstallDir "' +
    ExpandConstant('{app}') + '"';
  { La consola queda visible para que se vea el avance de la descarga. }
  if (not Exec('powershell.exe', Params, '', SW_SHOWNORMAL, ewWaitUntilTerminated, Code)) or (Code <> 0) then
    MsgBox('No se pudo completar la instalacion.' + #13#10 +
      'Comprueba la conexion a internet y vuelve a ejecutar el instalador.', mbError, MB_OK);
end;
