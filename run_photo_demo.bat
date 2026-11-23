@echo off
rem Photo demo in the browser (Gradio). Double-click to start; close this window to stop.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The virtual environment .venv was not found in this folder. See README for the setup.
  pause
  exit /b 1
)
echo Starting the photo demo. The browser opens by itself: http://127.0.0.1:7860
echo The first run with player detection loads the YOLO model (a few seconds).
echo Close this window to stop the demo.
".venv\Scripts\python.exe" app\photo_demo_app.py %*
pause
