"""
One-time build script: the kana side of JMdict that build_index.py skips, written to data/jmdict/kana.json.

Usage: python build_kana.py /path/to/JMdict_e     (download: http://ftp.edrdg.org/pub/Nihongo/JMdict_e.gz, gunzip first)

index.json is keyed by kanji spelling, so a word JMdict only writes in kana (もう, ありがとう, ところで) has no meaning there.
Output: {"kanaOnly": {...}, "usuallyKana": {...}}, each reading -> [{"readings": [...], "senses": [{"pos", "gloss"}]}] (the record shape
of index.json, at most 4 senses per entry):
  kanaOnly     entries with no kanji spelling at all (もう, ところで)
  usuallyKana  entries that HAVE a kanji spelling but whose first sense is tagged "uk" (word usually written using kana alone):
               とうとう (到頭), さっき (先刻), もうすぐ. When several words share a reading, this is the one a kana text means (とうとう is
               "finally", not 等々 "et cetera"). These records also carry "kanji": the entry's spellings, so a caller can tell a real
               everyday word (到頭) from a rare one (槻 for つき).
Used by core/expressions.py (meaning fallback + kana-only expressions).
"""

import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

_MAX_SENSES = 4
_USUALLY_KANA = "word usually written using kana alone"


def buildKana(jmdictPath: str) -> dict:
    root = ET.parse(jmdictPath).getroot()
    kanaOnly, usuallyKana = defaultdict(list), defaultdict(list)
    for entry in root.findall("entry"):
        rebs = [r.findtext("reb") for r in entry.findall("r_ele")]
        kebs = [k.findtext("keb") for k in entry.findall("k_ele")]
        senses, firstIsUk = [], False
        for sense in entry.findall("sense"):
            glosses = [g.text for g in sense.findall("gloss") if g.text]
            if glosses:
                if not senses:
                    firstIsUk = any(_USUALLY_KANA in (m.text or "") for m in sense.findall("misc"))
                senses.append({"pos": [p.text for p in sense.findall("pos")], "gloss": glosses[:6]})
        if not senses:
            continue
        if not kebs:
            for reb in rebs:
                kanaOnly[reb].append({"readings": rebs, "senses": senses[:_MAX_SENSES]})
        elif firstIsUk:
            for reb in rebs:
                usuallyKana[reb].append({"readings": rebs, "senses": senses[:_MAX_SENSES], "kanji": kebs})
    return {"kanaOnly": dict(kanaOnly), "usuallyKana": dict(usuallyKana)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python build_kana.py /path/to/JMdict_e")
        sys.exit(1)
    built = buildKana(sys.argv[1])
    outPath = Path(__file__).parent / "kana.json"
    with open(outPath, "w", encoding="utf-8") as f:
        json.dump(built, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Wrote {len(built['kanaOnly'])} kana-only and {len(built['usuallyKana'])} usually-kana readings to {outPath}")
