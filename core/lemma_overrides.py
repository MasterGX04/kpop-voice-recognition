"""
Spelling rules for Add text. When the tagger writes a kana word under a kanji lemma nobody uses or that is a different word
(とうとう -> 蕩々 "vast", つき -> 突き "thrust"), the learner replaces that lemma with what they meant: kana ("use kana", step 1) or
another spelling of the same sound picked from core.expressions.spellingOptions (つき -> 月, step 2).

A rule is keyed by the exact kanji lemma the tagger produced and only applies when the text itself was typed in kana, so:
  - 叱る is a different lemma and is never touched by a rule on 然り, 付き is never touched by a rule on 突き,
  - 蕩々 typed in kanji is left alone,
  - other homophones of the kana are unaffected.
core.text_intake.parseSentence applies the rules; table lemma_override_ja (core/vocab_db.py; its column is still called `kana` from
step 1 but holds whatever spelling replaces the lemma).
"""

from core.vocab_db import getConnection
from core.vocab_store import now


def loadOverrides(conn=None) -> dict:
    """{tagger lemma: the lemma to use instead}."""
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        return dict(conn.execute("SELECT lemma, kana FROM lemma_override_ja").fetchall())
    finally:
        if ownConn:
            conn.close()


def listOverrides() -> list:
    """[{"lemma", "kana"}], newest first - "kana" is the replacement lemma (kana or another spelling)."""
    conn = getConnection()
    try:
        return [{"lemma": l, "kana": k} for l, k in
                conn.execute("SELECT lemma, kana FROM lemma_override_ja ORDER BY created_at DESC, rowid DESC").fetchall()]
    finally:
        conn.close()


def saveOverride(lemma: str, kana: str) -> bool:
    """Replace `lemma` by `kana` (a kana word or another spelling of the same sound). Returns True if it is a new rule."""
    lemma, kana = (lemma or "").strip(), (kana or "").strip()
    if not lemma or not kana:
        raise ValueError("A rule needs the lemma and what to use instead.")
    if lemma == kana or any(ch.isascii() and ch.isalnum() for ch in kana):
        raise ValueError("The replacement must be Japanese and different from the lemma.")
    conn = getConnection()
    try:
        existing = conn.execute("SELECT 1 FROM lemma_override_ja WHERE lemma = ?", (lemma,)).fetchone()
        conn.execute("INSERT OR REPLACE INTO lemma_override_ja (lemma, kana, created_at) VALUES (?, ?, ?)", (lemma, kana, now()))
        conn.commit()
        return existing is None
    finally:
        conn.close()


def deleteOverride(lemma: str) -> bool:
    conn = getConnection()
    try:
        cursor = conn.execute("DELETE FROM lemma_override_ja WHERE lemma = ?", ((lemma or "").strip(),))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()
