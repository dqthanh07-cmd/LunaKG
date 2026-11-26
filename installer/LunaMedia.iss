#define AppName "LunaKG"
#define AppVersion "1.0.0"
#define PayloadDir AddBackslash(SourcePath) + "..\dist\payload"

[Setup]
AppId={{7B459397-A086-4FBF-B1B7-5D435F02822D}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\LunaMedia
DefaultGroupName=LunaKG
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir=..\dist
OutputBaseFilename=LunaKG-Setup
SetupIconFile=..\branding\LunaMedia.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=LunaKG
UninstallDisplayIcon={app}\LunaKG.exe
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Tạo lối tắt LunaKG trên Desktop"; GroupDescription: "Lối tắt:"; Flags: unchecked

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Excludes: "libvlc\win-arm64\*;libvlc\win-x86\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\LunaKG"; Filename: "{app}\LunaKG.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\LunaKG"; Filename: "{app}\LunaKG.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\LunaKG.exe"; Description: "Mở LunaKG"; Flags: nowait postinstall skipifsilent
