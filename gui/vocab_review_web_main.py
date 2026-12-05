"""
Process entry point for the PyWebView vocab review window (Milestone 1 of
.claude/FLASHCARD_WEB_UPGRADE_PLAN.md). Runs as its own OS process, launched by
gui.vocab_review_launcher.openVocabReviewWindow() - see that module's docstring for why this isn't
a thread in the main Tkinter process.

Dev: `python -m gui.vocab_review_web_main`. Frozen: the packaged exe re-invoked with
`--vocab-review` (see gui/voice_recognition_gui.py's __main__ block and
gui.vocab_review_launcher).
"""

import json
import os
import sys

import webview

from gui.vocab_review_api import VocabReviewApi
from gui.vocab_review_launcher import CHILD_WINDOW_TITLE, TAP_WINDOW_TITLE


def _resourcePath(*parts):
    # Same idiom as gui/voice_recognition_gui.py's resourcePath()/gui/audio_tester.py's
    # resourcePath() - dev falls back to the project root two levels up from this file.
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, *parts)


def runStandalone(argv=None):
    indexPath = _resourcePath("gui", "web", "vocab_review", "index.html")
    startup = None
    argv = list(argv or [])
    if "--tap" in argv:      # one-lyric tap-along window: the request is a JSON file written by the Tk app
        requestPath = argv[argv.index("--tap") + 1]
        with open(requestPath, "r", encoding="utf-8") as f:
            startup = json.load(f)
        try:
            os.remove(requestPath)
        except OSError:
            pass
    api = VocabReviewApi(startup)
    window = webview.create_window(
        TAP_WINDOW_TITLE if startup else CHILD_WINDOW_TITLE,
        indexPath,
        js_api=api,
        width=900 if startup else 760,
        height=780 if startup else 680,
        min_size=(560, 420),
        # pywebview defaults to text_select=False, which injects "user-select: none" over the whole page and
        # makes the card unselectable/uncopyable. Buttons stay non-selectable via style.css.
        text_select=True,
    )

    # Cut the audio the moment the window starts closing (not whenever the process finally exits),
    # and once more after the event loop returns. Handlers return None so they never cancel a close.
    def _stopAudio(*_):
        api.shutdown()

    window.events.closing += _stopAudio
    window.events.closed += _stopAudio
    webview.start()
    api.shutdown()
    # Leave without normal interpreter finalization: pythonnet (pywebview's Windows layer) crashes in its unload step ("GIL must
    # always be released...") and the process then never exits - a zombie that outlived its closed window. Audio is already
    # stopped above and every DB write is committed per call, so nothing is lost.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    runStandalone(sys.argv)
