"""
The example-sentence bank (data/sentences/tatoeba.json, built by data/sentences/build.py from Tatoeba) and the rules for choosing
sentences for one flashcard word. Pure lookup - nothing here touches the flashcard DB (core/sentence_matcher.py does).

Which sentences fit a word (candidatesFor):
  - the sentence contains the word. Matched by the tagger's lemma; a word the book writes in kana (いじめる, whose lemma the tagger
    gives as 苛める) also matches a sentence that uses its kanji form, but ONLY when the dictionary gives both the same first meaning
    (so はし "chopsticks" never matches a sentence about 橋 "bridge").
  - nothing in it is harder than the word's own level (never below N4), and at most one content word is on no JLPT list.
Ranked easiest first: unlisted words, then hardness above N4, then distance from a comfortable length (14 characters). Two sentences
that start the same way are not both picked, so the three examples differ.
"""

import json
import os

from core import jlpt_levels
from core.kanji_reference import _containsKanji, _hasJapaneseScript, _katakanaToHiragana, isContentWord, lookupJapaneseMeaning

_BANK_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sentences", "tatoeba.json")
_RANK = {"N5": 0, "N4": 1, "N3": 2, "N2": 3, "N1": 4}
COMFORT_LENGTH = 14

_rows = None
_byLemma = None
_byReading = None


def contentWords(tagger, text):
    """[(lemma, hiragana reading, isName)] for the content words of `text`, in order (shared with data/sentences/build.py)."""
    out = []
    for word in tagger(text):
        if not _hasJapaneseScript(word.surface) or not isContentWord(word):
            continue
        lemma = (word.feature.lemma or word.surface).split("-", 1)[0]
        lForm = getattr(word.feature, "lForm", None) or word.surface
        out.append((lemma, _katakanaToHiragana(lForm), word.feature.pos2 == "固有名詞"))
    return out


def loadBank() -> list:
    global _rows, _byLemma, _byReading
    if _rows is None:
        with open(_BANK_PATH, "r", encoding="utf-8") as f:
            _rows = json.load(f)
        _byLemma, _byReading = {}, {}
        for i, row in enumerate(_rows):
            for lemma, reading in row["w"]:
                _byLemma.setdefault(lemma, []).append(i)
                _byReading.setdefault(reading, []).append(i)
    return _rows


def _firstGloss(lemma: str, reading: str):
    try:
        return ((lookupJapaneseMeaning(lemma, reading) or {}).get("gloss") or [None])[0]
    except Exception:
        return None


def _kanaOnly(text: str) -> bool:
    return not _containsKanji(text)


def hitsFor(cardLemma: str, cardGloss=None) -> list:
    """Indexes (into loadBank()) of every sentence containing the word - by lemma, plus, for a kana card, the same word written with
    kanji when its dictionary meaning agrees (see module docstring)."""
    rows = loadBank()
    hits = list(_byLemma.get(cardLemma, ()))
    if _kanaOnly(cardLemma) and cardGloss:
        seen = set(hits)
        for i in _byReading.get(_katakanaToHiragana(cardLemma), ()):
            if i in seen:
                continue
            for lemma, reading in rows[i]["w"]:
                if reading == _katakanaToHiragana(cardLemma) and _containsKanji(lemma) and _firstGloss(lemma, reading) == cardGloss:
                    hits.append(i)
                    seen.add(i)
                    break
    return hits


def kanjiShare(ja: str) -> float:
    """Kanji as a share of the kanji + hiragana in a sentence (0 = all kana, 1 = all kanji); katakana and punctuation don't count."""
    kanji = sum(1 for c in ja if _containsKanji(c))
    hira = sum(1 for c in ja if "ぁ" <= c <= "ゖ")
    return kanji / (kanji + hira) if kanji + hira else 0.0


def rankOf(row: dict, cardLemma: str = "") -> tuple:
    """
    Lower is better (see module docstring). Kanji come before length: a sentence that writes the card's own word in kana
    (ひどくやせた for 痩せる) or is mostly hiragana (赤ちゃんはみんなかわいいわ) loses to one that shows the kanji, in 0.1 steps of kanji share.
    """
    wordInKana = 1 if _containsKanji(cardLemma) and not any(c in row["ja"] for c in cardLemma if _containsKanji(c)) else 0
    kanaHeavy = round((1 - kanjiShare(row["ja"])) * 10)
    return (row["unk"], max(0, row["lv"] - 1), wordInKana, kanaHeavy, abs(len(row["ja"]) - COMFORT_LENGTH))


def candidatesFor(cardLemma: str, cardReading: str = None, cardGloss=None, limit: int = 3, exclude=()) -> list:
    """Up to `limit` bank rows for the word, easiest first and mutually different. `exclude` = sentence ids to skip."""
    rows = loadBank()
    level = jlpt_levels.getVocabLevel(cardLemma, cardReading)
    ceiling = max(1, _RANK.get(level, 1))
    excluded = set(exclude)
    pool = [rows[i] for i in hitsFor(cardLemma, cardGloss)
            if rows[i]["lv"] <= ceiling and rows[i]["unk"] <= 1 and rows[i]["id"] not in excluded]
    pool.sort(key=lambda row: rankOf(row, cardLemma))
    picked, starts = [], set()
    for row in pool:
        start = row["ja"][:6]
        if start in starts:
            continue
        starts.add(start)
        picked.append(row)
        if len(picked) >= limit:
            break
    return picked
