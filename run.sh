#!/bin/bash
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"   # so ffmpeg is found even when launched from Finder
exec ./venv/bin/python -m gui.voice_recognition_gui
