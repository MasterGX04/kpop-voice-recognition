"""
One-time build script: pull the NANORI readings (name-only readings, e.g. 夏 -> な, 紗 -> さ, 一 -> かず) out of kanjidic2.xml into
data/kanjidic2/nanori.json = {kanji: [hiragana, ...]}. Kept apart from readings.json (on/kun/pinyin) so that file is untouched.
Used by core/name_readings.py to judge whether a candidate name reading is made of readings its kanji really have.

Usage: python build_nanori.py /path/to/kanjidic2.xml[.gz]
Download source: http://www.edrdg.org/kanjidic/kanjidic2.xml.gz
"""

import gzip
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def buildNanori(path: str) -> dict:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        root = ET.parse(f).getroot()
    out = {}
    for char in root.findall("character"):
        literal = char.findtext("literal")
        nanori = [(n.text or "").strip() for n in char.findall("reading_meaning/nanori")]
        nanori = [n for n in nanori if n]
        if literal and nanori:
            out[literal] = nanori
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python build_nanori.py /path/to/kanjidic2.xml[.gz]")
        sys.exit(1)
    nanori = buildNanori(sys.argv[1])
    outPath = Path(__file__).parent / "nanori.json"
    with open(outPath, "w", encoding="utf-8") as f:
        json.dump(nanori, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Wrote {len(nanori)} characters to {outPath}")
