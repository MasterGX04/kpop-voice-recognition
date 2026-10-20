"""
Run the same hard grammar lines through several Gemini models and print the answers one after another, so
you can judge accuracy before choosing a model (set GEMINI_MODEL in .env). Makes real API calls (free tier
is fine) and bypasses the cache so each model is genuinely asked.

    python -m core.gemini_compare                                   # flash vs flash-lite
    python -m core.gemini_compare gemini-2.5-flash gemini-3.1-flash-lite
    python -m core.gemini_compare --line "食べさせられたくない"       # your own line (repeatable)
"""

import sys
import time

from core.gemini_client import GeminiError, _makeClient, explainLine, loadApiKey
from core.grammar_breakdown import breakdownLine, groupIntoChunks

DEFAULT_MODELS = ["gemini-3.5-flash-lite"]   # the only one that answered on 2026-10-14; pass more by name

# Chosen because each hides a different trap: a pattern (なくていい), a stacked chain
# (causative-passive + want + negative + past), a contraction (ちゃう), a conditional.
DEFAULT_LINES = [
    "答えなんてなくていい",
    "行かせられたくなかった",
    "泣いちゃうよ",
    "読めばよかった",
]


def _show(result, seconds):
    print(f"  ({seconds:.1f}s)  translation: {result['translation']}")
    for c in result["chunks"]:
        print(f"  - {c.get('surface')}: {c.get('form')}")
        print(f"      how: {c.get('how_it_works')}")
        if c.get("nuance"):
            print(f"      nuance: {c['nuance']}")
    for ph in result.get("phrases", []):
        print(f"  * {ph.get('surface')}: casual {ph.get('casual')}   polite {ph.get('polite')}")


def main(argv) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    models, lines, i = [], [], 0
    while i < len(argv):
        if argv[i] == "--line" and i + 1 < len(argv):
            lines.append(argv[i + 1])
            i += 2
        else:
            models.append(argv[i])
            i += 1
    models = models or DEFAULT_MODELS
    lines = lines or DEFAULT_LINES

    key = loadApiKey()
    if not key:
        print("No key found - see `python -m core.gemini_client`.")
        return 1
    client = _makeClient(key)

    for line in lines:
        chunks = groupIntoChunks(breakdownLine(line))
        print("\n" + "=" * 70)
        print(line)
        print("local split: " + " | ".join(c["surface"] for c in chunks))
        for model in models:
            print(f"\n[{model}]")
            start = time.time()
            try:
                _show(explainLine(line, "Japanese", chunks, client=client, useCache=False, model=model),
                      time.time() - start)
            except GeminiError as exc:
                print("  FAILED:", exc)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
