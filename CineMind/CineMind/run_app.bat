@echo off
REM CineMind - one command to install and launch on Windows.
cd /d "%~dp0"

if not exist .venv (
  echo Creating virtual environment...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)

call .venv\Scripts\activate.bat

python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt

if not exist artifacts\cinemind_models.joblib (
  echo Training models, about a minute...
  python -m src.train_all
)

python -m streamlit run app.py
pause
