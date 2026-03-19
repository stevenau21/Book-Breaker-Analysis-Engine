@echo off
title Book Breaker
cd /d "%~dp0"
echo Launching Book Breaker from virtual environment...
.\.venv\Scripts\python.exe book_ui.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo ------------------------------------------
    echo An error occurred. Press any key to close.
    pause > nul
)
