#!/bin/bash
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
exec ./venv/bin/python -m gui.vocab_review_web_main
