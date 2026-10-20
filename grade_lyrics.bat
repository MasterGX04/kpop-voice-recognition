@echo off
rem Copy a song's Japanese lyrics, double-click this, press Enter: it grades them (see core/lyric_grader.py).
chcp 65001 >nul
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m core.lyric_grader %*
) else (
    python -m core.lyric_grader %*
)
echo.
pause
