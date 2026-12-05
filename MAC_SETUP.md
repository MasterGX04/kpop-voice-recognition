# Setting this project up on a Mac

Written 2026-12-05 from a read-through of the Windows copy. **Nothing here has been run on a Mac yet** — the code
changes in section 4 are a checklist, not a record of what was tested. Work top to bottom.

The project is a Tkinter labeling app (`gui/voice_recognition_gui.py`) plus a pywebview flashcard window
(`gui/vocab_review_web_main.py`). The flashcard / lyrics / karaoke features are the part you actually use day to day;
the ML voice-recognition stack (torch etc.) is optional.

---

## 1. What goes where (the three buckets)

| Bucket | How it travels | Size |
|---|---|---|
| **Code, labels, lyrics, member/group images, dictionaries (small ones)** | GitHub (`git clone`) | ~160 MB repo |
| **Songs and videos** (`training_data/<group>/*.mp3 .mp4 .wav .flac`) | Your hard drive: `G:\Recovered Data\Voice Recognition\training_data` | ~27 GB |
| **Things that are git-ignored but the app needs** (your flashcard DB, `.env`, big derived data) | Copy by hand (USB/AirDrop/cloud) | ~80 MB |

### 1a. Songs/videos on the drive: what is missing (scanned 2026-12-05)

The drive copy is a full snapshot except the songs added most recently. Every file that exists on both sides is
byte-identical in size. **All `_vocals.wav` stems are on the drive**; what is missing are the original
`.mp3`/`.mp4` (playback and the music video) for these songs. Copy them from the PC (total about 0.67 GB):

| Group | Missing on the drive |
|---|---|
| BTS | `Boy In Luv (Japanese Ver.).mp3`, `Boy With Luv (Japanese ver.).mp3`, `Film out.mp3`, `For You.mp3`, `Lights.mp3`, `Path.flac` (the drive has `Path.wav` instead, so Path is playable; flac is just the original), `lyrics/Boy With Luv Lyrics.html`, `lyrics/For You Lyrics.html`, `lyrics/Lights Lyrics.html` |
| Fifty Fifty | `Took It Too Far.flac` |
| ITZY | `RINGO.mp3`, `RINGO.mp4` |
| IVE | `CRUMBS.mp3`, `Girls Girls Girls.mp3`, `Glow Motion.mp3`, `Looks Can Kill.mp3`, `Looks Can Kill.mp4`, `Mirror Mirror.mp3`, `SNAKESKIN.mp3`, `New folder/` (2 color-coded lyric html files) |
| NMIXX | `Birthday Wish.mp3`, `Birthday Wish.mp4`, `LOUD.mp3` |
| TWICE | `BDZ.mp3`, `Better.mp3`, `Better.mp4`, `Perfect World.mp3`, `Perfect World.mp4`, 2 color-coded lyric html files |

18 songs have their original audio on the PC only (19 `.mp3`/`.flac` files, counting Path, plus 5 `.mp4`). The `.html` lyric pages are
saved web pages and are small. Put them on the drive in the same folders so the drive is a complete backup.

### 1b. Group icons and member images (needed for the video overlay)

These are **in git** (`group_icons/` 822 files / 78 MB, `member_images/` 128 files / 54 MB), so a clone brings them.
The drive copy is slightly stale, so do **not** use it as the source:

- `group_icons/IVE/Looks Can Kill/` (18 pngs) and `group_icons/NMIXX/Strange Muse/` (18 pngs) are not on the drive.
- `member_images/IVE/_album_art/looks_can_killl.png` is not on the drive.
- `IVE/group.json` and `NMIXX/group.json` differ slightly (the PC ones are newer).

Make sure those 36+1 files are committed (section 2) before you clone, otherwise they exist only on the PC.

### 1c. Do NOT copy the drive's `saved_labels/` over the repo's

The drive's `saved_labels/` is older: it lacks 142 files (labels/lyrics/taps for the newest songs: Boy In Luv,
CRUMBS, Girls Girls Girls, Glow Motion, Mirror Mirror, BDZ, ...) and 40 files differ, mostly with the PC newer.
Labels are in git; take them from there.

---

## 2. What to push to GitHub first

Remote: `origin = https://github.com/MasterGX04/kpop-voice-recognition.git`, branch `main`, currently 1 commit ahead
of origin and about 150 changed files not yet committed (staged, unstaged and untracked mixed).

**Already ignored by `.gitignore` (stays off GitHub):** `venv/`, `pyannote-env/`, `__pycache__`, all `*.mp3 *.wav *.mp4
*.m4a *.flac *.ogg *.pkl *.npy`, `ffmpeg.exe`/`ffprobe.exe`/`*.exe`, `.env`, `gemini_cache/`, `audits/`, `build/`,
`dist/`, `cache_audio/`, `vocal_stem_separations/`, `kanji_reference/`, `thumbnails/`, `finished_videos/`,
`background_videos/`, `tmpdir/`, `*_history.json`, `_song_stats_cache.json`, and `data/*` except the whitelisted
dictionary folders (`jp2t cedict jmdict kanjidic2 ko_wiktionary grammar jlpt`).

**Still to commit and push (is wanted on the Mac):**

- Staged/modified: `core/`, `gui/`, `saved_labels/`, `groups.json`, `requirements.txt`, `.claude/*.md`, `commands.txt`.
- Untracked new files — `git add` these (nothing built on top of them works without them):
  - `core/connect_corpus.py connect_gemini.py connect_mining.py connect_quiz.py expressions.py furigana.py
    lemma_overrides.py level_loader.py sentence_audio.py sentence_bank.py sentence_matcher.py` and their `test_*.py`
  - `data/jmdict/kana.json` (17.5 MB) and `data/jmdict/build_kana.py`
  - `scripts/tts_test.py`
  - `training_data/TWICE/` and `training_data/IVE/New folder/` (small lyric html)
  - the new `saved_labels/*` files for BoyInLuv / CRUMBS / Girls Girls Girls / BDZ and their `taps/`
  - the new `group_icons/IVE/Looks Can Kill/`, `group_icons/NMIXX/Strange Muse/`, `member_images/IVE/_album_art/looks_can_killl.png`
- **Fix before committing:** `group_icons/TWICE/group.json` and `group_icons/Le Sserafim/group.json` contain
  `"mediaDir": "K:\\Python Projects\\Voice Recognition\\training_data\\..."`. Absolute Windows paths break on a Mac.
  Delete the `mediaDir` line (the app then defaults to `./training_data/<group>`, see `core/group_registry.py:290-307`)
  or change it to a relative path. Do the same for any other group.json that has one.
- The tracked `.git` folder also has two `tmp_obj_*` garbage files (14 MB). Harmless; `git gc --prune=now` cleans them.

**Suggested commands (PowerShell, from the project root):**

```powershell
# remove Windows-only absolute paths first (edit the two group.json files), then:
git add -A
git status            # eyeball: no .env, no .db, no media
git commit -m "Pre-Mac-move snapshot"
git push origin main
```

`.env` is ignored, so the Gemini key is not pushed. Check that the GitHub repo is **private** if you do not want your
lyric/label data public.

**Git-ignored but needed — copy by hand to the Mac (put in the same relative paths):**

| Path | Why | Size |
|---|---|---|
| `data/vocab_srs.db` | **Your flashcard progress (FSRS state).** Not in git. Back this up first. | 2.6 MB |
| `.env` | `GEMINI_API_KEY=...` for the grammar explanations / fresh sentences | tiny |
| `data/jmnedict/names.sqlite` | name-reading dictionary for text intake (rebuild: `data/jmnedict/build_index.py`) | 28 MB |
| `data/sentences/` | Tatoeba sentences + own sentences (rebuild: `data/sentences/build.py`) | 18 MB |
| `data/sentence_audio/` | cached TTS mp3s (Keita/Nanami); regenerable with `core.sentence_audio --apply` | 21 MB |
| `data/connect_sentences/`, `data/compressed_words.txt`, `data/false_friends.json` | quiz/word data | 1.3 MB |
| `gemini_cache/` | optional; cached Gemini answers | 0.3 MB |
| `ffmpeg`/`ffprobe` | not copied; install natively (section 3) | — |

Skip: `venv/`, `pyannote-env/`, `dist/`, `build/`, `audits/` (1.8 GB), `cache_audio/` (1.7 GB), `tmpdir/`,
`vocal_stem_separations/`, the `data/vocab_srs.db.bak-*` files (keep one or two if you like).

Optional but recommended: add the DB to your backups, e.g. `cp data/vocab_srs.db ~/Dropbox/` before every big session.

---

## 3. Mac environment setup

Assumes Apple Silicon, macOS 13+, Homebrew installed.

```bash
brew install python@3.13 python-tk@3.13 ffmpeg git
# python-tk is required: Tkinter is NOT in Homebrew's python@3.13 by default.
# Check:  python3.13 -m tkinter   (a small test window should appear)

git clone https://github.com/MasterGX04/kpop-voice-recognition.git "Voice Recognition"
cd "Voice Recognition"

python3.13 -m venv venv
source venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install --no-deps -r requirements-hanja.txt     # Korean hanja (see that file)
# optional, only for voice-recognition predictions / training:
# python -m pip install -r requirements-ml.txt
```

Expected pip hiccups (not verified on a Mac):

- `pywebview==6.2.1` pulls `pyobjc` on macOS; it is large and takes a few minutes. This is normal.
- `opencv-python`, `pygame`, `librosa`, `kiwipiepy==0.23.2`, `fugashi`, `unidic-lite` all publish arm64 wheels.
  If `fugashi` complains about MeCab, `brew install mecab` is not needed because `unidic-lite` bundles the dictionary.
- `audioop-lts` is only needed on 3.13; it installs fine.
- `requirements.txt` has comments with `venv\Scripts\python` Windows examples; those lines are just text.

Then place the files:

```bash
# songs + videos: copy G:\...\training_data\<group>\* from the hard drive into ./training_data/<group>/
# plus the 19 audio files / 5 mp4 listed in section 1a that are only on the PC.
# then copy data/vocab_srs.db, .env, data/jmnedict, data/sentences, data/sentence_audio, data/connect_sentences, ...
```

Mac filesystems are case-insensitive by default and use decomposed Unicode (NFD) for filenames. Song names with Korean,
Japanese, or `Ver.`/`ver.` capitalisation (e.g. `Boy In Luv (Japanese Ver.)` vs `Boy With Luv (Japanese ver.)`)
usually still work, but if a song says "No audio file found" for a Korean/Japanese title, it is the NFC/NFD
mismatch. Fix: `python -c "import unicodedata,os..."` renaming files to NFC, or normalise in the lookup code.

---

## 4. Code changes needed for macOS

I scanned `gui/ core/ scripts/ ml/` for Windows-isms. Ordered by what blocks you.

### 4a. Hard blockers (the app crashes or a feature is dead)

1. **`gui/vocab_review_launcher.py:37`**: `_user32 = ctypes.windll.user32` runs at import time → `AttributeError` on Mac the
   moment the lyrics app opens the flashcard window (`gui/audio_tester.py:2426, 3380` import it lazily, and
   `gui/vocab_review_web_main.py:19` imports it at the top). Wrap in `if sys.platform == "win32":` and make
   `_reparentInBackground` a no-op elsewhere. The Win32 parenting only keeps the flashcard window on top of the lyrics
   window; on Mac the flashcard just opens as its own window.
2. **`gui/video_record.py:5-6`**: `ctypes.WinDLL("user32")` / `"gdi32"`: crashes at import, and
   `gui/VideoTrack.py:13` imports `captureWindowClientRGBA` at the top, so **the main GUI will not start on a Mac** until
   this is guarded. The function is a `PrintWindow` screen capture of the Tk window used when exporting a video. Guard
   the import in `video_record.py`, and for Mac either (a) replace it with `mss`/`PIL.ImageGrab` of the window rect, or
   (b) temporarily make it raise "video export not supported on macOS yet". Pick (b) first to get the app launching.
3. **`ffmpeg.exe` / `ffprobe.exe`**: `gui/VideoTrack.py:1038, 1538`, `core/util_functions.py:388` call
   `resourcePath("ffmpeg.exe")`. On Mac there is no such file in the project. Change to `shutil.which("ffmpeg")`
   (and `"ffprobe"`) with a fall-back to `resourcePath(...)`. Also the `ffmpeg.exe` / `ffprobe.exe` in the repo
   root are Windows binaries and are ignored by git, so they will not be on the Mac anyway.
4. **`gui/voice_recognition_gui.py:2588`**: `root.iconbitmap(resourcePath("images","logo.ico"))` raises a `TclError` on
   Mac. Wrap in `try/except TclError` (or `if sys.platform == "win32"`), optionally use `iconphoto` with a png.
5. **`run.bat`, `run_flashcard.bat`, `grade_lyrics.bat`**: these call `venv\Scripts\pythonw.exe`. Replace with shell
   scripts (section 5). `pythonw` does not exist on Mac; run `python -m gui.voice_recognition_gui` instead.
6. **Absolute Windows paths in `group_icons/*/group.json`** (`K:\...`): see section 2. `core/group_registry.py:303`
   treats a non-absolute path as relative to the app, so a plain delete is enough.

### 4b. Tk behaviour differences (the app runs but feels wrong)

- **Mouse wheel**: `<MouseWheel>` handlers divide `e.delta` by 120 (`gui/add_labels_menu.py:85`,
  `lyrics_editor.py:432, 1076`, `voice_recognition_gui.py:999, 1437`). On macOS `delta` is already 1, 2, 3...
  so `int(delta/120)` becomes **0 → nothing scrolls**. Use one helper: `step = -e.delta if sys.platform == "darwin"
  else -int(e.delta/120)`.
- **Right-click**: `<Button-3>` is right-click on Windows. On macOS Tk the secondary button is **`<Button-2>`**
  (two-finger tap/ctrl-click). Used for lyric right click (`audio_tester.py:3282`), label menu
  (`add_labels_menu.py:218`), group menu (`voice_recognition_gui.py:320, 1378`), and the tap-along window. Bind both:
  `for ev in ("<Button-2>", "<Button-3>"): widget.bind(ev, handler)`. Caution: `thumbnail_functions.py:337-338`
  already binds `<Button-2>` as "exit", so keep that separate.
- **Shortcuts**: `<Control-s>`, `<Control-z>`, `<Control-y>`, `<Control-g>`, ... work on Mac with the physical
  Control key. To use ⌘ as well, add `<Command-...>` twins. Not required.
- **Fonts**: labels use `Arial`, `Helvetica`, and `vocab_review.py:93` uses `Segoe UI`. These all fall back to a default on
  Mac (fine). Japanese/Korean glyphs: Tk uses system CJK fallback. `gui/line_distribution_panel.py:393-394` tries
  `ImageFont.truetype("arial.ttf")` inside a try; it is already wrapped, so it falls back silently. `fonts/*.ttf` is
  committed and cross-platform.
- **Dark-mode window drawing**: Tk 8.6 on macOS can look odd with `tk.Label(bg=...)`; if buttons look unstyled use
  `tk.Button(highlightbackground=...)` or `ttk`.
- **Python 3.13 + Tk**: python.org's installer bundles Tk 8.6.15; Homebrew's needs `python-tk@3.13`.

### 4c. Flashcard window (pywebview)

- `pywebview` uses the Cocoa WebKit backend on Mac (needs `pyobjc`, installed with the package). No `pythonnet`.
- `gui/vocab_review_web_main.py:63-68` ends with `os._exit(0)` to dodge a pythonnet crash. On Mac that is harmless
  (audio is stopped, DB commits are per call) but you can leave it.
- `gui/vocab_review_launcher.py:62-72` spawns `sys.executable -m gui.vocab_review_web_main`: that works as is on Mac.
- The window is found by title ("Vocab Review") only for the Win32 reparent trick. Not needed on Mac.
- Audio: flashcard audio uses `pygame`/ffmpeg; `pygame.mixer` works on Mac. If a clip fails to play, check
  `ffmpeg -version` works in the same shell the app was launched from (a GUI launched from Finder does not inherit your
  shell PATH; see section 5).

### 4d. ML stack (only if you want predictions / training)

- `ml/model_predictor.py:292` and `ml/speaker_embedding.py:7` pick `cuda` else `cpu`. On Apple Silicon add `mps`:
  `"cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"`. Some ops may
  need `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- `ml/extract_adlibs.py:70` hardcodes `--device cuda`.
- `commands.txt` has PowerShell backtick-continued training commands with `K:\...`. On Mac use `\` continuations and
  relative paths (`--root .`).
- `requirements-ml.txt` was never verified on Python 3.13, so this may need a separate 3.11 venv.
- `models/*.pth` (IVE, aespa) and `muq_pca_256.npz` are committed (small).

### 4e. Packaging

`voice_recognition_gui.spec` is Windows only (`ffmpeg.exe`, `images\\logo.ico`, backslash paths). Skip the exe build on
Mac. Just run from source.

### 4f. Test suite

Tests (`core/test_*.py`) are plain `unittest`; run on Mac with `python -m unittest discover -s core -p "test_*.py"` after
the data is in place. A few tests mention `venv/Scripts/python.exe` only in docstrings.
Run them *before* changing anything to get a baseline, then again after the changes.

---

## 5. Launch scripts for the Mac

Replace the three `.bat` files (keep the `.bat`s for the PC). Save these in the project root and `chmod +x *.sh`.

`run.sh`
```bash
#!/bin/bash
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"          # so ffmpeg is found even when launched from Finder
exec ./venv/bin/python -m gui.voice_recognition_gui
```

`run_flashcard.sh`
```bash
#!/bin/bash
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
exec ./venv/bin/python -m gui.vocab_review_web_main
```

`grade_lyrics.sh`
```bash
#!/bin/bash
cd "$(dirname "$0")"
./venv/bin/python -X utf8 -m core.lyric_grader "$@"
```

Every doc/CLI snippet in the code that says `venv/Scripts/python.exe -X utf8 -m core.xxx` becomes
`./venv/bin/python -X utf8 -m core.xxx` on Mac.

---

## 6. Smoke-test order on the Mac

1. `./venv/bin/python -c "import tkinter, webview, cv2, pygame, librosa, fugashi, kiwipiepy; print('ok')"`
2. `ffmpeg -version`
3. Unit tests (4f).
4. `./run_flashcard.sh`: flashcards open, your due cards are there (proves `data/vocab_srs.db` was copied), a lyric
   sentence plays audio (proves `training_data/` + ffmpeg).
5. `./run.sh` after fixing 4a(1-4): pick a group, confirm the member icons render (that checks `group_icons/`).
6. Open a song from the "newly added" list in 1a (e.g. IVE / CRUMBS): confirms those mp3s were copied.
7. Right-click on a lyric line and scroll a long list: these are the Mac-specific Tk fixes in 4b.
8. Export a video last, since it needs the `video_record.py` replacement (4a-2) and ffmpeg.

## 7. Quick symptom table

| Symptom | Cause | Fix |
|---|---|---|
| `AttributeError: module 'ctypes' has no attribute 'windll'` / `WinDLL` | 4a-1 / 4a-2 not guarded | guard with `sys.platform == "win32"` |
| `_tkinter.TclError: bitmap "...logo.ico" not defined` | 4a-4 | skip `iconbitmap` on Mac |
| `ModuleNotFoundError: _tkinter` | Homebrew python without Tk | `brew install python-tk@3.13` |
| Lists don't scroll | 4b mouse wheel delta | use the helper |
| Right-click does nothing | 4b `<Button-3>` | bind `<Button-2>` too |
| `FileNotFoundError: ... ffmpeg.exe` | 4a-3 | use `shutil.which("ffmpeg")` |
| Flashcard window never appears | launched from Finder, no PATH; or pywebview/pyobjc missing | run from Terminal, `pip show pyobjc-core` |
| "No audio file found" for a song | file not copied (see 1a), or NFC/NFD filename | copy the file / normalise name |
| Cards are all "new" | `data/vocab_srs.db` not copied | copy it (2.6 MB) |
| Gemini explanation fails | `.env` missing | recreate `GEMINI_API_KEY=...` |
| Name lookup says "dictionary not built" | `data/jmnedict/names.sqlite` missing | copy or run `data/jmnedict/build_index.py` |
| Group shows no members / wrong folder | `mediaDir` still holds `K:\...` | remove that key from `group.json` |
