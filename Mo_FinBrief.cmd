@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" -c "import streamlit, pdfplumber, pydantic" >nul 2>&1
if errorlevel 1 (
  echo Thieu thu vien. Xem HUONG_DAN_WEB.md de cai dat.
  pause
  exit /b 1
)
set "OMP_NUM_THREADS=5"
set "MKL_NUM_THREADS=5"
"%PYTHON%" -c "import urllib.request as u; assert u.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=1).read()==b'ok'" >nul 2>&1
if not errorlevel 1 (
  start "" "http://127.0.0.1:8501"
  exit /b
)
"%PYTHON%" -m streamlit run streamlit_app.py --server.headless=false --server.port 8501
if errorlevel 1 pause
