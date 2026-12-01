@echo off
cd /d "%~dp0"
echo Starting AI Image Detector...
python app.py
echo.
echo Server stopped (or failed to start - see any error above).
pause
