@echo off
rem Double-click to start Mouse Telemetry Studio. Keep this window open while you work;
rem close it (or press Ctrl+C) to stop the program. Your marks are saved as you go.
cd /d "%~dp0"
title Mouse Telemetry Studio
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8321"
python -m server.app --port 8321
echo.
echo The program has stopped. If it was already running, just open http://127.0.0.1:8321
pause
