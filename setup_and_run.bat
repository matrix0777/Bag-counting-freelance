@echo off
echo ============================================
echo Bag Counting System - Setup and Run
echo ============================================
echo.

REM Check if virtual environment exists
if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment
        pause
        exit /b 1
    )
)

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo.
echo Installing/upgrading dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

if errorlevel 1 (
    echo Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo Checking for .env file...
if not exist ".env" (
    echo Creating .env from template...
    copy .env.example .env
    echo.
    echo Please edit .env file with your configuration before running.
    echo Press any key to open .env file...
    pause > nul
    notepad .env
)

echo.
echo ============================================
echo Starting Bag Counting System...
echo ============================================
echo.
echo Controls:
echo   Q - Quit
echo   R - Reset counter
echo   S - Save screenshot
echo.

python main.py

echo.
echo System terminated.
pause
