@echo off
cd /d "%~dp0"
if not exist ".english_env\Scripts\python.exe" (
    echo Please follow the English setup instructions in README.md.
    pause
    exit /b 1
)
".english_env\Scripts\python.exe" -X utf8 english_live.py
if errorlevel 1 pause
