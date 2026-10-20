"""
One-time build script: collapse the OpenJLPT json files (not committed - see NOTICE.md) into the compact
data/jlpt/levels.json used by core/jlpt_levels.py.

Usage: python build_levels.py /path/to/openjlpt/data/json
Download source: https://pypi.org/project/openjlpt/ (the wheel is a zip; the json folder is inside).
"""

import json
import sys
from pathlib import Path

LEVELS = ["N5", "N4", "N3", "N2", "N1"]     # easiest first: a word listed at several levels keeps the easiest


def buildLevels(jsonDir: str) -> dict:
    vocab = {}
    kanji = {}
    root = Path(jsonDir)
    for level in LEVELS:
        for entry in json.loads((root / "vocab" / f"{level.lower()}.json").read_text(encoding="utf-8")):
            vocab.setdefault(entry["word"], level)
        for entry in json.loads((root / "kanji" / f"{level.lower()}.json").read_text(encoding="utf-8")):
            kanji.setdefault(entry["character"], level)
    return {"vocab": vocab, "kanji": kanji}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python build_levels.py /path/to/openjlpt/data/json")
        sys.exit(1)

    levels = buildLevels(sys.argv[1])
    outPath = Path(__file__).parent / "levels.json"
    outPath.write_text(json.dumps(levels, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(levels['vocab'])} vocab + {len(levels['kanji'])} kanji levels to {outPath}")
