@echo off
chcp 65001 >nul
rem NSFWスタイル制御 調整アプリ（声ガチャ）を起動する。ダブルクリックでOK。
cd /d "%~dp0Irodori-TTS"
echo アプリを起動中... しばらくするとブラウザで http://127.0.0.1:7860 が開けます。
uv run --no-sync python ..\eval\app.py
pause
