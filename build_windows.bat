@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Virtual environment not found. Run setup first.
  exit /b 1
)
call .venv\Scripts\activate
pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed --name VoiceToTextApp app.py
echo Build complete. EXE is in dist\VoiceToTextApp.exe
