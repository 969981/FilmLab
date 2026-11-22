; FilmLab installer (Inno Setup 6)
; Build:  ISCC.exe /DFlavor=light packaging\filmlab.iss     (or /DFlavor=full)

#ifndef Flavor
  #define Flavor "light"
#endif
#define MyAppName "FilmLab"
#define MyAppVersion "1.1.4"
#define MyAppExe "FilmLab.exe"
#if Flavor == "full"
  #define FlavorName "with local AI"
#else
  #define FlavorName "light"
#endif

[Setup]
AppId={{6F2C1E7A-3B5D-4C8E-9A1F-F11A5B0C0DE1}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion} ({#FlavorName})
AppPublisher=FilmLab
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\installer
OutputBaseFilename=FilmLab-Setup-{#MyAppVersion}-{#Flavor}
SetupIconFile=..\filmlab\assets\filmlab.ico
UninstallDisplayIcon={app}\{#MyAppExe}
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SolidCompression=yes
#if Flavor == "full"
Compression=lzma2/fast
; PyTorch makes the full build larger than one setup file may be: split into .bin slices
DiskSpanning=yes
DiskSliceSize=1500000000
#else
Compression=lzma2/max
#endif

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "openwith"; Description: "Add ""Edit with FilmLab"" when right-clicking RAF, DNG, JPG, PNG and TIFF files"; GroupDescription: "Integration:"

[Files]
Source: "..\dist\{#Flavor}\FilmLab\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.raf\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.raf\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.raf\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.dng\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.jpg\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.jpg\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.jpg\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.jpeg\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.jpeg\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.jpeg\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.png\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.png\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.png\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tif\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tif\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tif\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tiff\shell\FilmLab"; ValueType: string; ValueName: ""; ValueData: "Edit with FilmLab"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tiff\shell\FilmLab"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\FilmLab.exe"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.tiff\shell\FilmLab\command"; ValueType: string; ValueName: ""; ValueData: """{app}\FilmLab.exe"" ""%1"""; Tasks: openwith

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Messages]
#if Flavor == "full"
WelcomeLabel2=This will install [name/ver] on your computer.%n%nThis version includes the offline AI editor (FLUX.2 [klein] 4B). The AI model itself (~16 GB) is downloaded the first time you use it, unless it is already on this computer.%n%nYour presets and settings are kept in %LOCALAPPDATA%\FilmLab.
#else
WelcomeLabel2=This will install [name/ver] on your computer.%n%nThis light version contains the film simulation, the editing tools and the Gemini AI engine. The offline AI editor is only in the full installer.%n%nYour presets and settings are kept in %LOCALAPPDATA%\FilmLab.
#endif
