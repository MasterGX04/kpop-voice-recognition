"""
Japanese words whose characters mean something different in Mandarin (.claude/QUIZ_SUITE_PLAN.md, M4), e.g. 手紙 is a
letter in Japanese but "toilet paper" in Mandarin. Hand-curated in data/false_friends.json - each Mandarin meaning was
checked against CC-CEDICT when the list was written. The list is deliberately not auto-generated: comparing glosses finds
near-synonyms far more often than real traps, so a wrong entry would teach a wrong "trap" meaning.

An entry is {"lemma", "zh", "note"}: `zh` is the Mandarin sense (shown as the tempting wrong answer), `note` is a short
reminder of the Japanese sense. The Japanese meaning itself comes from the learner's own card, so the two never drift.
"""

import json
import os

_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "false_friends.json")

_entries = None


def _load() -> dict:
    global _entries
    if _entries is None:
        with open(_PATH, "r", encoding="utf-8") as f:
            _entries = {e["lemma"]: e for e in json.load(f)}
    return _entries


def get(lemma: str):
    """The false-friend entry for a lemma, or None."""
    return _load().get(lemma)


def problems(rawEntries: list) -> list:
    """Human-readable problems with a list of entries (empty when it is fine). Used by the tests so a hand edit that
    breaks the file is caught."""
    found, seen = [], set()
    for i, e in enumerate(rawEntries):
        lemma = e.get("lemma") if isinstance(e, dict) else None
        if not lemma or not isinstance(lemma, str):
            found.append(f"entry {i}: missing lemma")
            continue
        if lemma in seen:
            found.append(f"{lemma}: listed twice")
        seen.add(lemma)
        if not (e.get("zh") or "").strip():
            found.append(f"{lemma}: missing zh meaning")
        if not (e.get("note") or "").strip():
            found.append(f"{lemma}: missing note")
    return found
