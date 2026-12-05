"""
Try neural Japanese text-to-speech (edge-tts) on a few of the example sentences already in your flashcard DB. Read-only: nothing
is written to the DB; the audio goes to a folder you can open (default: a temp folder, printed at the end).

    venv/Scripts/python.exe -X utf8 scripts/tts_test.py              # 3 random Tatoeba sentences, both voices, then play them
    venv/Scripts/python.exe -X utf8 scripts/tts_test.py --n 5 --voice Nanami --no-play
    venv/Scripts/python.exe -X utf8 scripts/tts_test.py --text "駅で友達を待っています。"
    venv/Scripts/python.exe -X utf8 scripts/tts_test.py --rate -15%   # slower speech (e.g. -20%); the voice's speed is "+0%"

Needs internet (edge-tts talks to Microsoft's online service). Prints the time each clip took and its size.
"""

import argparse
import asyncio
import os
import random
import sqlite3
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICES = {"Nanami": "ja-JP-NanamiNeural", "Keita": "ja-JP-KeitaNeural"}


def pickSentences(n):
    conn = sqlite3.connect(os.path.join(ROOT, "data", "vocab_srs.db"))
    try:
        rows = conn.execute(
            """SELECT DISTINCT o.lyric_line, t.english FROM vocab_occurrence_ja o
               LEFT JOIN sentence_translation t ON t.lyric_id = o.lyric_id WHERE o.song_title = 'Tatoeba'""").fetchall()
    finally:
        conn.close()
    random.shuffle(rows)
    return rows[:n]


async def synth(edge_tts, text, voice, rate, path):
    start = time.time()
    await edge_tts.Communicate(text, voice, rate=rate).save(path)
    return time.time() - start


async def main(args):
    import edge_tts
    out = args.out or tempfile.mkdtemp(prefix="tts_test_")
    os.makedirs(out, exist_ok=True)
    items = [(args.text, None)] if args.text else pickSentences(args.n)
    if not items:
        print("No Tatoeba sentences in the DB - pass --text instead.")
        return
    voices = [VOICES[args.voice]] if args.voice else list(VOICES.values())
    files = []
    for i, (ja, en) in enumerate(items, 1):
        print(f"\n[{i}] {ja}" + (f"\n    {en}" if en else ""))
        for voice in voices:
            path = os.path.join(out, f"{i}_{voice.split('-')[2].replace('Neural', '')}.mp3")
            try:
                secs = await synth(edge_tts, ja, voice, args.rate, path)
            except Exception as exc:
                print(f"    {voice}: FAILED - {exc!r}")
                continue
            print(f"    {voice}: {os.path.getsize(path) / 1024:.0f} KB in {secs:.1f}s -> {path}")
            files.append(path)
    print("\nAudio folder:", out)
    if files and not args.no_play:
        import pygame
        pygame.mixer.init()
        for path in files:
            print("playing", os.path.basename(path))
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.music.unload()
            time.sleep(0.4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=3, help="how many DB sentences")
    parser.add_argument("--text", help="speak this text instead of DB sentences")
    parser.add_argument("--voice", choices=list(VOICES), help="one voice only (default both)")
    parser.add_argument("--rate", default="+0%", help='speed, e.g. "-15%%"')
    parser.add_argument("--out", help="folder for the mp3 files")
    parser.add_argument("--no-play", action="store_true", help="only generate the files")
    asyncio.run(main(parser.parse_args()))
