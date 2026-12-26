# Mac / cross-platform changes

Running log of what was changed so the Windows-written code also works on macOS.
Started 2026-12-10. Companion to `MAC_SETUP.md` (the setup checklist).

## Fixed

| Problem on Mac | Fix | Where |
|---|---|---|
| **Crash on every text prompt** (`invalid command name "::tk::unsupported::MacWindowStyle"`). The Homebrew Python uses Tk 9.1, which removed a command that `tkinter.simpledialog` calls. | Replaced `simpledialog` with our own `askString` / `askInteger` (plain Toplevel, works everywhere). **Do not use `simpledialog` in new code.** | `gui/platform_utils.py`; used in `voice_recognition_gui.py`, `audio_tester.py`, `vocab_review.py` |
| **Mouse-wheel scrolling did nothing.** Windows wheel deltas are multiples of 120, Mac sends ~1-5, so `int(delta / 120)` was 0. | `wheelUnits(event)` handles both. On Mac it divides the delta and carries the remainder (first version scrolled far too fast); tune `MAC_WHEEL_DIVISOR` in `platform_utils.py`. | `platform_utils.py`; used in `voice_recognition_gui.py`, `add_labels_menu.py`, `lyrics_editor.py` |
| **Thumbnail path split on a backslash** (`rsplit('\\')`), so it found no `background.jpg` on Mac. | `os.path.dirname(...)`. | `audio_tester.py` `createThumbnail` |
| **Black text on a dark background** in dark mode (member names). Hard-coded `fg="black"` while the window background follows macOS. | Dropped the hard-coded colour on member names so Tk uses the system text colour. Muted greys / red headers use `themedFg(widget, light, dark)`, which looks at the widget's real background. There is no manual toggle: it follows the OS appearance when the app starts. | `platform_utils.py` (`isDarkBackground`, `themedFg`); `voice_recognition_gui.py` |
| **Vocab / Tap Along window** used Win32 `ctypes` calls to stay stacked above the main window. | Windows-only code is now imported only on Windows. On Mac the window opens as a normal separate window (macOS can't parent a window across processes). | `gui/vocab_review_launcher.py` |
| **Dead space under the background video.** Not really Mac-specific: the layout is a fixed 16:9 box, and the video was sized to that box. Any window taller than 16:9 (the Mac screen/window is about 1.59:1) left a strip below the video. | The video is now sized to *cover* the left panel: the largest of the 16:9 layout height, the real canvas height, and the height needed to reach the lyrics panel edge (matters for portrait videos). | `audio_tester.py` `_applyCanvasResize` |

## Known gaps (not fixed)

- **Video export** is Windows-only (`gui/video_record_win.py` uses Win32 screen capture). `gui/video_record.py` raises
  "not supported on macOS yet". A Mac version needs a different capture method (e.g. `mss` / `ImageGrab` on the Tk window rect).
- **Dark mode is read once at startup.** If you switch macOS appearance while the app is open, restart it.
- **Dark-mode polish:** colours on some other labels (e.g. `#666666` greys in the delete-label dialog) are readable but
  dim in dark mode; only the clearly broken ones were changed.
- **Fonts:** `Segoe UI` in `vocab_review.py` falls back to a default font on Mac (cosmetic).
- **Docs** still mention `venv/Scripts/python.exe` in a few docstrings (Windows path; on Mac use `venv/bin/python`).
- **Flashcard window needs `pywebview`**: pinned in `requirements.txt` and installed in `venv` (with the pyobjc WebKit
  packages). On Mac it uses the built-in WebKit view; no WebView2. Not yet opened on a Mac.
- Nothing in the GUI has been click-tested by me; changes were compile-checked and the dialog helper was smoke-tested.
