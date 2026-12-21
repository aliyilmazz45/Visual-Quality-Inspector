@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-demo\Scripts\pythonw.exe" (
    start "" ".venv-demo\Scripts\pythonw.exe" "scripts\run_desktop.py"
    exit /b
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "scripts\run_desktop.py"
    exit /b
)
echo Python ortami bulunamadi. README kurulum adimlarini uygulayin.
pause
exit /b 1
