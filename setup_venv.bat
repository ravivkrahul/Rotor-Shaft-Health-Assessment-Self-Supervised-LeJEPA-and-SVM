@echo off
REM Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM
REM Create .venv, install the package (editable) + all dependencies (Windows).
REM   setup_venv.bat          default
REM   setup_venv.bat --cpu    CPU-only torch wheel
cd /d "%~dp0"
python -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if "%1"=="--cpu" pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt || goto :err
pip install -e . || goto :err
echo.
echo Done. Activate with:  .venv\Scripts\activate
echo Run pipeline:         lejepa-svm
echo Run dashboard:        streamlit run dashboard\app.py
goto :eof
:err
echo Setup failed.
exit /b 1
