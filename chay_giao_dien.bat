@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=%USERPROFILE%\venvs\visent\Scripts\python.exe"
if not exist "%PY%" (
    echo Chua thay moi truong Python o %USERPROFILE%\venvs\visent. Xem muc Cai dat trong README.md.
    pause
    exit /b 1
)
"%PY%" -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Lan dau chay: dang cai thu vien giao dien, mat vai phut...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Cai dat that bai. Kiem tra mang roi mo lai file nay.
        pause
        exit /b 1
    )
)
"%PY%" scripts\start_ui.py
pause
