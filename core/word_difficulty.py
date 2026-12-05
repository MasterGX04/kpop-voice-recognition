"""
How hard is a word for THIS learner? Used by core/lyric_grader.py. One bucket per word:

  easy     - cheap: a JLPT N5-N3 word, or a COMMON word made only of N5-N3 kanji (顔, 明るい, 決まる)
  known / learning - the word is already in the learner's flashcards (core/known_vocab.py), graduated / started
  cognate  - a confirmed Chinese word (decided by the caller; it outranks everything else)
  mid      - a JLPT N2 word, or a common word that uses a harder kanji (内緒, 花束)
  hard     - a JLPT N1 word, or a word with a priority tag but not a common one (黄昏, 紡ぐ)
  rare     - in no priority list at all: literary, or an unusual spelling (拠り所, 振り解く, 毒林檎)

Two signals are combined and the EASIER wins, so a gap or quirk in one source cannot make a basic word look hard:
  1. the JLPT list (core/jlpt_levels.py): community lists, patchy - 顔 is missing and 決まる is N1 while 決める is N4;
  2. the word's form: JMdict priority tags (data/jmdict/priority.json) say whether it is common or rare, and the
     kanji levels say how hard its characters are. A common word is only called easy when every kanji is N5-N3,
     because corpus frequency alone is biased toward newspaper vocabulary (悪化, 圧力 are frequent but not basic).
"""

import json
import os

from core import jlpt_levels

_PRIORITY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "jmdict", "priority.json")
_COMMON_BAND = 24            # nf band at or below this (about the 12,000 most frequent words) counts as common
_EASY_KANJI = {"N5", "N4", "N3"}

_priority = None

# Easier first. "cognate" ties with "easy" and is chosen by the caller before any of this runs.
BUCKET_RANK = {"known": 0, "learning": 0, "easy": 0, "cognate": 0, "mid": 1, "hard": 2, "rare": 3}
_LEVEL_BUCKET = {"N5": "easy", "N4": "easy", "N3": "easy", "N2": "mid", "N1": "hard"}


def _loadPriority() -> dict:
    global _priority
    if _priority is None:
        with open(_PRIORITY_PATH, "r", encoding="utf-8") as f:
            _priority = json.load(f)
    return _priority


def _isKanji(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF


def _spellingsToCheck(lemma: str, reading: str = None) -> list:
    """The lemma, its explicit variant spellings (core/jlpt_levels), and - only for a word with no kanji at all - its
    reading. A kanji word's reading is NOT looked up: many unrelated words share a reading (こうき), so it would match
    the wrong entry."""
    spellings = list(jlpt_levels._spellings(lemma))
    if reading and not any(_isKanji(ch) for ch in lemma) and reading not in spellings:
        spellings.append(reading)
    return spellings


def formBucket(lemma: str, reading: str = None) -> str:
    """Bucket from the word's own form (priority tags + kanji levels), ignoring the JLPT word list."""
    priority = _loadPriority()
    hits = [priority[s] for s in _spellingsToCheck(lemma, reading) if s in priority]
    if not hits:
        return "rare"
    bands = [h[0] for h in hits if h[0] is not None]
    isCommon = any(h[1] for h in hits) or (bool(bands) and min(bands) <= _COMMON_BAND)
    if not isCommon:
        return "hard"
    kanji = [ch for ch in lemma if _isKanji(ch)]
    if all(jlpt_levels.getKanjiLevel(ch) in _EASY_KANJI for ch in kanji):
        return "easy"           # also true for a kana-only word (no kanji to be hard)
    return "mid"


def classify(lemma: str, reading: str = None, hasCognate: bool = False, known: dict = None) -> dict:
    """{"bucket", "level" (JLPT or None), "formBucket", "why"} for one word - the easier of the JLPT-list bucket and
    the form bucket, with a confirmed Chinese cognate outranking both.

    `known` (core/known_vocab.loadKnownVocab) adds what the learner has actually studied: a graduated flashcard is
    "known" and a started one "learning" (both outrank everything). Otherwise, if every kanji of a harder word is N5-N3
    or appears in a word already studied, the word moves one step easier (hard / rare -> mid, mid -> easy): a Chinese
    reader who knows the characters can read and guess it even when the JLPT list calls it N1."""
    level = jlpt_levels.getVocabLevel(lemma, reading)
    fromForm = formBucket(lemma, reading)
    fromList = _LEVEL_BUCKET.get(level)
    status = (known or {}).get("status", {}).get(lemma)
    if status in ("known", "learning"):
        return {"bucket": status, "level": level, "formBucket": fromForm, "why": "in your flashcards"}
    if hasCognate:
        return {"bucket": "cognate", "level": level, "formBucket": fromForm, "why": "confirmed Chinese word"}
    candidates = [(b, why) for b, why in ((fromList, f"JLPT {level}"), (fromForm, "word form")) if b]
    bucket, why = min(candidates, key=lambda c: BUCKET_RANK[c[0]])
    kanji = [ch for ch in lemma if _isKanji(ch)]
    if known and kanji and bucket in ("mid", "hard", "rare"):
        knownKanji = known.get("kanji", set())
        if all(jlpt_levels.getKanjiLevel(ch) in _EASY_KANJI or ch in knownKanji for ch in kanji):
            bucket = {"mid": "easy", "hard": "mid", "rare": "mid"}[bucket]
            why = "all its kanji are known"
    return {"bucket": bucket, "level": level, "formBucket": fromForm, "why": why}
