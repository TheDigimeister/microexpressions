@echo off
echo Starting Microexpression Analysis...
echo.
echo Choose an option:
echo 1. Quick Test (Recommended for first run)
echo 2. Full Microexpression Analysis
echo.

set /p choice="Enter your choice (1 or 2): "

if "%choice%"=="1" (
    echo Starting Quick Test...
    C:/Users/Digimeister/Documents/Programming/microexpressions/.venv/Scripts/python.exe quick_test.py
) else if "%choice%"=="2" (
    echo Starting Full Analysis...
    C:/Users/Digimeister/Documents/Programming/microexpressions/.venv/Scripts/python.exe microexpression_analyzer.py
) else (
    echo Invalid choice. Please run the script again and choose 1 or 2.
)

pause
