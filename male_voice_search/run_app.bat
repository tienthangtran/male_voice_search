@echo off
setlocal
cd /d "%~dp0"
echo ========================================================
echo      KHOI DONG HE CSDL TIM KIEM GIONG NOI DAN ONG
echo ========================================================
echo.
set "PYTHONUTF8=1"
chcp 65001 >nul
echo Dia chi mac dinh: http://127.0.0.1:8013

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" app.py
    goto end
)

if exist "%LocalAppData%\Programs\Python\Python314\python.exe" (
    "%LocalAppData%\Programs\Python\Python314\python.exe" app.py
    goto end
)

where python >nul 2>nul
if %ERRORLEVEL% equ 0 (
    echo [OK] Dang chay voi Python tren he thong...
    python app.py
    goto end
)

where py >nul 2>nul
if %ERRORLEVEL% equ 0 (
    echo [OK] Dang chay voi Python launcher (py)...
    py -3 app.py
    goto end
)

echo [LOI] Khong tim thay Python tren may cua ban!
echo Vui long cai dat Python (khuyen nghi 3.10 tro len) va tick chon "Add Python to PATH".
echo.
pause

:end
pause
