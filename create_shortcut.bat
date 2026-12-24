@echo off
REM Crea el acceso directo de FacilEpub en el escritorio.
REM Se apoya en Create-Shortcut.ps1 para tener una sola version del codigo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Create-Shortcut.ps1"
