@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
chcp 65001 >nul
if not exist ".env" if not defined MYSQL_DB (
    echo [LOI] Tao .env theo README.md va chon schema MySQL cho ban demo.
    exit /b 1
)
set "PY_CMD=python"
if exist "%LocalAppData%\Programs\Python\Python314\python.exe" set "PY_CMD=%LocalAppData%\Programs\Python\Python314\python.exe"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"
"%PY_CMD%" scripts\build_db.py --backend mysql
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo [LOI] Kiem tra ket noi, quyen MySQL va duong dan kho WAV.
if /i not "%~1"=="--no-pause" pause
exit /b %RESULT%
