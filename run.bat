@echo off
title FaceGuard — AI Laptop Security
cd /d "%~dp0"
python main.py
if errorlevel 1 (
    echo.
    echo [ERROR] FaceGuard crashed. Check logs\faceguard.log for details.
    pause
)
