@echo off
rem Opens the flashcard (Vocab Review) window directly - no need to start the lyrics app first.
cd /d "%~dp0"
if not exist ".\venv\Scripts\pythonw.exe" (
    echo Could not find venv\Scripts\pythonw.exe - create the venv first ^(see requirements.txt^).
    pause
    exit /b 1
)
start "" ".\venv\Scripts\pythonw.exe" -m gui.vocab_review_web_main
exit
