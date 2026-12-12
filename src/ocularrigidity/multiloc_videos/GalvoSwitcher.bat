@echo off
rem Double-click to open the Galvo Table Switcher (keep this file next to galvo_switcher.py).
rem Windows 7 / 10 / 11; needs Python 3.8 or newer (3.8 is the last one that installs on Windows 7).
rem SOURCE: the folder of table choices (one sub-folder per table, each with a "B-scan movie.txt").
rem TARGET: the PLEX Elite galvo table folder.
rem OUTPUT: where the PLEX writes the acquisitions (<patient>\<yyyy-mm-dd>\<scan folder>).
set "SOURCE=%~dp0GalvoCreated"
set "TARGET=C:\Program Files\CZM\PLEX Elite\Config\GalvoTables"
set "OUTPUT=D:\Temp\Montreal_SCANS"
set "SCRIPT=%~dp0galvo_switcher.py"

rem The PLEX folder is under Program Files: ask for administrator rights if it is not writable.
(echo.> "%TARGET%\.galvo_switcher_test") 2>nul && (del "%TARGET%\.galvo_switcher_test") || (
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

rem pyw / pythonw run Python without a console window.
where pyw >nul 2>&1 && (start "" pyw "%SCRIPT%" "%SOURCE%" "%TARGET%" "%OUTPUT%" & exit /b)
where pythonw >nul 2>&1 && (start "" pythonw "%SCRIPT%" "%SOURCE%" "%TARGET%" "%OUTPUT%" & exit /b)
echo Python was not found.
echo Install Python 3.8 (the last version for Windows 7) from python.org,
echo with the default options (py launcher and tcl/tk included).
pause
