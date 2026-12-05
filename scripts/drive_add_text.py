"""
Reproduce an "Add text" screen bug without touching your real data: opens the real flashcard window on a COPY of data/vocab_srs.db
(under a unique window title, so it never grabs your own window), pastes the text, parses it, prints what the screen shows and saves a
screenshot of the window. Nothing is saved to your database and no audio is played.

    venv/Scripts/python.exe -I -X utf8 scripts/drive_add_text.py --text "高巻杏と雨宮蓮が来た" --source "Manga: X vol 1"
    venv/Scripts/python.exe -I -X utf8 scripts/drive_add_text.py --text "..." --save       # also press "Save" (still only the copy)

Options: --out DIR (screenshots + the DB copy, default a temp folder), --wait SECONDS (how long to let the name lookups finish).
The process always ends by itself (pythonnet cannot shut down normally, so it exits with os._exit after closing the window).
"""

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import shutil
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--text", required=True, help="the Japanese text to paste")
parser.add_argument("--source", default="Driver test", help='the Source box, e.g. "Manga: Title vol 3"')
parser.add_argument("--save", action="store_true", help="also press Save (on the DB copy)")
parser.add_argument("--click-kana", action="store_true", help='press "use kana" on every New words row that has it (saves rules on the DB copy), then re-print')
parser.add_argument("--pick", default=None, help='open "spelling..." on the first New words row and pick this spelling (e.g. 月), then re-print')
parser.add_argument("--out", default=None, help="folder for the screenshots and the DB copy")
parser.add_argument("--wait", type=float, default=6.0, help="seconds to wait for the name lookups after parsing")
args = parser.parse_args()

OUT = args.out or tempfile.mkdtemp(prefix="add_text_driver_")
os.makedirs(OUT, exist_ok=True)
dbCopy = os.path.join(OUT, "vocab_srs_copy.db")
shutil.copyfile(os.path.join(ROOT, "data", "vocab_srs.db"), dbCopy)
from core import vocab_db
vocab_db._DB_PATH = dbCopy

import webview
from PIL import Image
from gui.vocab_review_api import VocabReviewApi

TITLE = f"ADD-TEXT-DRIVER-{os.getpid()}"
api = VocabReviewApi(None)
window = webview.create_window(TITLE, os.path.join(ROOT, "gui", "web", "vocab_review", "index.html"),
                               js_api=api, width=900, height=1000, text_select=True)


def shot(name):
    """PrintWindow of THIS window only (never a screen grab, never focus)."""
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    hwnd = user32.FindWindowW(None, TITLE)
    rect = ctypes.wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    hdc = user32.GetWindowDC(hwnd)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    gdi32.SelectObject(mem, bmp)
    user32.PrintWindow(hwnd, mem, 2)

    class BMI(ctypes.Structure):
        _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32), ("biHeight", ctypes.c_int32),
                    ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                    ("biSizeImage", ctypes.c_uint32), ("x", ctypes.c_int32), ("y", ctypes.c_int32),
                    ("c", ctypes.c_uint32), ("i", ctypes.c_uint32)]
    bmi = BMI(ctypes.sizeof(BMI), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mem, bmp, 0, h, buf, ctypes.byref(bmi), 0)
    path = os.path.join(OUT, name)
    Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1).convert("RGB").save(path)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mem)
    user32.ReleaseDC(hwnd, hdc)
    return path


def js(code):
    return window.evaluate_js(code)


DUMP_NAMES = """Array.from(document.querySelectorAll('#addTextNamesList .add-text-name-row')).map(r => {
  const sel = r.querySelector('.name-split');
  return r.querySelector('.lemma').textContent + '  =>  ' + r.querySelector('.name-reading').value + '   [' + r.querySelector('.name-tag').textContent + ']'
    + (sel && !sel.hidden ? '   cuts: ' + Array.from(sel.options).map(o => o.textContent.trim()).join(' / ') : '');
}).join('\\n    ')"""
DUMP_WORDS = """Array.from(document.querySelectorAll('#addTextNewList .add-text-row')).map(r => r.querySelector('.lemma').textContent + ' ' + r.children[1].textContent + '  ' + r.children[3].textContent).join('\\n    ')"""
DUMP_DECK = "Array.from(document.querySelectorAll('.add-text-chip')).map(c => c.textContent).join(' | ')"


def run():
    try:
        time.sleep(6)
        js("document.querySelector('input[name=mode][value=addtext]').click()")
        time.sleep(0.8)
        js("document.getElementById('addTextSource').value = " + json.dumps(args.source))
        js("document.getElementById('addTextInput').value = " + json.dumps(args.text))
        js("document.getElementById('addTextParseBtn').click()")
        time.sleep(args.wait)
        print("NOTES:", js("Array.from(document.querySelectorAll('.add-text-note')).map(n => n.textContent).join(' | ')") or "(none)")
        print("NAMES:\n    " + (js(DUMP_NAMES) or "(none)"))
        print("NEW WORDS:\n    " + (js(DUMP_WORDS) or "(none)"))
        print("IN DECK / SUFFIXES:", js(DUMP_DECK) or "(none)")
        print("screenshot:", shot("parsed.png"))
        if args.pick:
            js("document.querySelector('#addTextNewList .kana-actions .kana-btn:last-child').click()")
            time.sleep(3)
            print("OPTIONS:\n    " + (js("Array.from(document.querySelectorAll('.spelling-opt')).map(o => o.textContent).join('\\n    ')") or "(none)"))
            print("screenshot:", shot("options.png"))
            js("Array.from(document.querySelectorAll('.spelling-opt')).find(o => o.querySelector('.lemma').textContent === " + json.dumps(args.pick) + ").click()")
            time.sleep(args.wait)
            print("AFTER PICK - NEW WORDS:\n    " + (js(DUMP_WORDS) or "(none)"))
            print("buttons:", js("Array.from(document.querySelectorAll('#addTextNewList .kana-btn')).map(b => b.textContent).join(' | ')") or "(none)")
            print("RULES:", js("document.getElementById('addTextKanaRulesSummary').textContent + ' :: ' + document.getElementById('addTextKanaRulesList').textContent"))
            print("screenshot:", shot("after_pick.png"))
        if args.click_kana:
            print("buttons:", js("Array.from(document.querySelectorAll('#addTextNewList .kana-btn')).map(b => b.textContent).join(' | ')") or "(none)")
            js("document.querySelectorAll('#addTextNewList .kana-btn').forEach(b => b.click())")
            time.sleep(args.wait)
            print("AFTER USE KANA - NEW WORDS:\n    " + (js(DUMP_WORDS) or "(none)"))
            print("buttons:", js("Array.from(document.querySelectorAll('#addTextNewList .kana-btn')).map(b => b.textContent).join(' | ')") or "(none)")
            print("RULES:", js("document.getElementById('addTextKanaRulesSummary').textContent + ' :: ' + document.getElementById('addTextKanaRulesList').textContent"))
            print("screenshot:", shot("after_kana.png"))
        if args.save:
            js("document.getElementById('addTextSaveBtn').click()")
            time.sleep(4)
            print("SAVE SUMMARY:", js("(document.getElementById('addTextSummary') || {}).textContent"))
            print("screenshot:", shot("saved.png"))
        print("banner:", js("document.getElementById('error-banner').hidden ? '(none)' : document.getElementById('error-banner').textContent"))
    except Exception as exc:
        print("DRIVER ERROR", repr(exc))
    finally:
        api.shutdown()
        window.destroy()


threading.Thread(target=run, daemon=True).start()
webview.start()
api.shutdown()
print("output folder:", OUT, flush=True)
os._exit(0)      # pythonnet cannot shut down normally
