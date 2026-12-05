"""
What the learner already has in the flashcard database (data/vocab_srs.db), for core/lyric_grader.py.

  known    - the word's card has graduated (FSRS Review state) on the Reading or Cloze track and is not suspended
  learning - a card exists and has been started (Learning / Relearning), or a confirmed Chinese cognate is saved
  queued   - saved in the DB but never studied (state New): no credit, it is still new to the learner

The kanji of every known / learning word also count as "known kanji", so a word the JLPT list calls N1 but whose
characters all appear in words already studied (or that are N5-N3) is not hard for this learner.

The database is opened read-only; a missing / unreadable file just means nothing is known.
"""

import os
import sqlite3

_DB_PATH = "data/vocab_srs.db"
_STATE_LEARNING, _STATE_REVIEW, _STATE_RELEARNING = 1, 2, 3


def _isKanji(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF


def loadKnownVocab(dbPath: str = _DB_PATH) -> dict:
    """{"status": {lemma: "known" | "learning" | "queued"}, "kanji": set of kanji from known/learning words}."""
    result = {"status": {}, "kanji": set()}
    if not os.path.exists(dbPath):
        return result
    try:
        conn = sqlite3.connect("file:" + os.path.abspath(dbPath).replace("\\", "/") + "?mode=ro", uri=True)
        try:
            rows = conn.execute(
                """SELECT v.lemma, s.reading_state, s.cloze_state, s.reading_suspended, s.cloze_suspended
                   FROM vocab_ja v LEFT JOIN srs_card_ja s ON s.vocab_ja_id = v.id""").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return result
    for lemma, rState, cState, rSusp, cSusp in rows:
        states = [st for st, susp in ((rState, rSusp), (cState, cSusp)) if st is not None and not susp]
        if _STATE_REVIEW in states:
            status = "known"
        elif any(st in (_STATE_LEARNING, _STATE_RELEARNING) for st in states):
            status = "learning"
        else:
            status = "queued"
        result["status"][lemma] = status
        if status != "queued":
            result["kanji"].update(ch for ch in lemma if _isKanji(ch))
    return result
