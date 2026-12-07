@echo off
title GestureDrum Vision Launcher
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run: python -m venv venv
    pause
    exit /b 1
)

echo Starting GestureDrum Audio Listener on UDP port 9005...
start "GestureDrum Audio Listener (Port 9005)" cmd /k "cd /d "%~dp0" && venv\Scripts\python.exe tools\osc_audio_player.py"

timeout /t 2 /nobreak >nul
echo Starting GestureDrum Vision Webcam Tracker...
venv\Scripts\python.exe main.py --external-audio-only
