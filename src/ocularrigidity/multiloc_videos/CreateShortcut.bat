@echo off
rem Run once on the PLEX: puts a "Galvo Switcher" shortcut with its icon on the desktop.
rem Keep this file next to GalvoSwitcher.bat and galvo_switcher.ico (re-run it if the folder moves).
powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Galvo Switcher.lnk'); $s.TargetPath = '%~dp0GalvoSwitcher.bat'; $s.WorkingDirectory = '%~dp0'; $s.IconLocation = '%~dp0galvo_switcher.ico,0'; $s.WindowStyle = 7; $s.Description = 'Choose the B-scan movie galvo table'; $s.Save()" && (
    echo Shortcut "Galvo Switcher" created on the desktop.
) || (
    echo Could not create the shortcut.
)
pause
