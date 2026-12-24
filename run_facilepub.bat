@echo off
REM FacilEpub Launcher
REM Este script ejecuta FacilEpub sin necesidad de usar terminal

cd /d "%~dp0"
call venv\Scripts\activate.bat
python -m src.main --gui
pause
