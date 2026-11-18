@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3.12) || (set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe")
%PY% -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
echo.
echo Done. Start the program with FilmLab.bat
pause
