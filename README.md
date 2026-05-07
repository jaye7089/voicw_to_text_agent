# Voice to Text Agent

A local Windows desktop app that records microphone audio and converts speech to text using Whisper.

## Features

- Real-time microphone recording with Start/Stop controls
- Whisper model selection (`tiny`, `base`, and more)
- Language selection with optional English-only output mode
- Audio chunk size and sample rate controls
- Built-in mic audio enhancement for cleaner transcription
- Live transcript panel with Copy, Save, and Clear actions
- Optional CLI mode for terminal usage

## Prerequisites

- Windows 10/11
- Python 3.10+ (recommended)
- A working microphone with Windows permission enabled

## Setup

Open a terminal in:

`C:\Users\O L Jayanth\OneDrive\Documents\voice_to_text_agent`

Then run:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Desktop UI

```powershell
python app.py --model tiny
```

## Run in CLI Mode (Optional)

```powershell
python app.py --cli --model tiny --language en --chunk-seconds 5
```

## Build Windows Executable

```powershell
build_windows.bat
```

After build, the executable is available at:

`dist\VoiceToTextApp.exe`

## Tips

- On first run, Whisper model files are downloaded automatically.
- Use `tiny` for fastest speed and `base` for better transcription quality.
- If no audio is captured, re-check microphone privacy permissions in Windows Settings.
