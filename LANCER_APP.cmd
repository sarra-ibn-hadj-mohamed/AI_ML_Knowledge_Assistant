@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement .venv absent. Suivre les instructions du README.md.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python -m streamlit run streamlit_app.py
pause
