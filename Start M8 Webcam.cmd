@echo off
cd /d "%~dp0"
echo Loading the M8 model. Click Start camera in the app when ready.
python -X utf8 "%~dp0m8_live.py" %*
if errorlevel 1 pause
