@echo off
rem Installs the packages, checks the project, then starts the app.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
.venv\Scripts\python scripts\preflight.py
if errorlevel 1 goto failed
.venv\Scripts\python -m streamlit run app.py %*
goto :eof
:failed
echo.
echo Something failed. Read the message above.
pause
