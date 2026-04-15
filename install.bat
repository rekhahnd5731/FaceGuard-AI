@echo off
title FaceGuard — Installer
color 0B

echo ============================================================
echo   FaceGuard AI Face Authentication -- Dependency Installer
echo   NO Visual C++ / dlib / CMake needed!
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Download from https://python.org
    pause
    exit /b 1
)

echo Python found:
python --version
echo.

echo [1/3] Upgrading pip...
python -m pip install --upgrade pip --quiet

echo [2/3] Installing OpenCV (with face recognition built-in)...
pip install opencv-contrib-python numpy Pillow
if errorlevel 1 (
    echo [ERROR] OpenCV install failed. Check your internet connection.
    pause
    exit /b 1
)

echo [3/3] Installing CustomTkinter GUI...
pip install customtkinter
if errorlevel 1 (
    echo [ERROR] CustomTkinter install failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   SUCCESS! All dependencies installed.
echo   Run FaceGuard by double-clicking run.bat
echo   Or:  python main.py
echo ============================================================
echo.
pause
