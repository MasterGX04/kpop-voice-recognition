"""
Finds which grammar patterns are worth adding to data/grammar/patterns.json.

Scans every Japanese lyric line in saved_labels/, breaks each into chunks (a content word plus the
function words trailing it), and counts the trailing sequences - e.g. 食べ+たく+なかっ+た has the tail
たい+無い+た. The most frequent ones that are not already a pattern are the expressions you actually
meet, so those are the only ones worth writing a gloss for. Run:

    python -m core.grammar_miner            # top 40
    python -m core.grammar_miner 100        # top 100
"""

import codecs
import glob
import json
import os
import sys
from collections import Counter

from core.grammar_breakdown import breakdownLine, groupIntoChunks
from core.kanji_reference import _SAVED_LABELS_GLOB, _isJapaneseLyricEntry
from core.lyric_text import stripAll


def _lyricLines(labelsGlob=_SAVED_LABELS_GLOB):
    for path in sorted(glob.glob(labelsGlob)):
        with codecs.open(path, "r", encoding="utf-8", errors="ignore") as f:
            try:
                entries = json.load(f)
            except json.JSONDecodeError:
                continue
        if not isinstance(entries, list):
            continue
        for entry in entries:
            text = stripAll(entry.get("korean") or "")
            if text.strip() and _isJapaneseLyricEntry(entry):
                yield text


def mineTails(lines):
    """Return [(tailLemmas, count, hasGap, exampleSurface)] sorted by frequency. A tail is the run of
    non-pattern function words after a chunk's head; `hasGap` means one of them has no gloss."""
    counts, examples, gaps = Counter(), {}, {}
    for text in lines:
        for chunk in groupIntoChunks(breakdownLine(text)):
            tail = chunk["tail"]
            if not tail or any(e["role"] == "pattern" for e in tail):
                continue
            key = tuple(e["lemma"] for e in tail)
            counts[key] += 1
            examples.setdefault(key, chunk["surface"])
            gaps[key] = gaps.get(key, False) or any(e["gloss"] is None for e in tail)
    return [(key, n, gaps[key], examples[key]) for key, n in counts.most_common()]


def main(top=40):
    rows = mineTails(_lyricLines())
    print(f"{'count':>5}  {'gap':3}  tail lemmas  (example)")
    for key, n, gap, example in [r for r in rows if len(r[0]) >= 2 or r[2]][:top]:
        print(f"{n:>5}  {'!' if gap else ' ':3}  {'+'.join(key)}  ({example})")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
