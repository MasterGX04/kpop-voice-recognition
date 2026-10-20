"""
JLPT level lookup for vocabulary and kanji (.claude/JLPT_LEVEL_STRIP_PLAN.md, M1). Reads the compact
data/jlpt/levels.json (see data/jlpt/NOTICE.md for the source and licence). The levels are Jonathan Waller's
community lists - the JLPT publishes no official ones - so treat them as a rough guide. Returns None when a
word or kanji is not on any list (common for literary words and unusual spellings); that is an expected case,
not an error.
"""

import json
import os

_LEVELS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "jlpt", "levels.json")

_levels = None


def _loadLevels() -> dict:
    global _levels
    if _levels is None:
        with open(_LEVELS_PATH, "r", encoding="utf-8") as f:
            _levels = json.load(f)
    return _levels


_RANK = {"N5": 0, "N4": 1, "N3": 2, "N2": 3, "N1": 4}

# Explicit variant spellings (.claude/JLPT_LEVEL_STRIP_PLAN.md, M4a). The lyric DB keeps the spelling the lyrics use
# (Traditional / old-form characters, poetic kanji), while the JLPT lists use the standard one, so the word is
# "not on the list" even though it is the same word. Deliberately a short hand-checked list, not a guess: a wrong
# mapping would put a misleading level on a card. Every target below exists in data/jlpt/levels.json.
#
# Old-form character -> the modern character the lists use. Applied inside any word.
_VARIANT_CHARS = {"樣": "様", "殘": "残", "隨": "随", "遲": "遅", "竝": "並", "繫": "繋", "觸": "触"}

# Whole word -> the same word in the list's spelling (poetic kanji, okurigana variants, potential-form lemma).
_VARIANT_WORDS = {
    "想う": "思う",      # おもう - the poetic character for the same verb
    "出逢う": "出会う",   # であう
    "失くす": "無くす",   # なくす
    "隣り": "隣",         # となり
    "計れる": "計る",     # はかる - the tokenizer left the potential form as the lemma
    "町角": "街角",       # まちかど
}


def _foldChars(text: str) -> str:
    return text.translate(str.maketrans(_VARIANT_CHARS))


def _spellings(lemma: str) -> list:
    """The lemma plus its explicit variant spellings, originals first."""
    out = [lemma]
    for alt in (_foldChars(lemma), _VARIANT_WORDS.get(lemma)):
        if alt and alt not in out:
            out.append(alt)
    return out


def getVocabLevel(lemma: str, reading: str = None):
    """"N5".."N1" for a word, or None. Checks the lemma, its explicit variant spellings and its kana reading, and
    keeps the EASIER level: kana-only words such as もう are listed by their kana, and a word people normally write
    in kana (何処 = どこ) has a rare kanji spelling that the lists rank as N1 although the kana word is N5."""
    vocab = _loadLevels()["vocab"]
    candidates = _spellings(lemma) + ([reading] if reading else [])
    found = [vocab[c] for c in candidates if c in vocab]
    return min(found, key=_RANK.__getitem__) if found else None


def getKanjiLevel(char: str):
    """"N5".."N1" for a single kanji, or None. An old-form character gets its modern form's level."""
    kanji = _loadLevels()["kanji"]
    return kanji.get(char) or kanji.get(_VARIANT_CHARS.get(char, char))


def describeWord(lemma: str, reading: str = None) -> dict:
    """What the flashcard strip shows for one word (M2): the word's own level plus one row per distinct kanji
    in the lemma, in order - {char, level, on, kun}. `on` / `kun` come from KANJIDIC2 (data/kanjidic2); kun readings
    keep its "." okurigana boundary (つよ.い). A kanji with no KANJIDIC2 entry gets empty reading lists."""
    from core.kanji_reference import _isKanji, _loadKanjiReadings
    readings = _loadKanjiReadings()
    rows = []
    seen = set()
    for ch in lemma or "":
        if ch in seen or not _isKanji(ch):
            continue
        seen.add(ch)
        entry = readings.get(ch) or {}
        rows.append({"char": ch, "level": getKanjiLevel(ch),
                     "on": list(entry.get("on", [])), "kun": list(entry.get("kun", []))})
    return {"jlptLevel": getVocabLevel(lemma, reading), "kanji": rows}
