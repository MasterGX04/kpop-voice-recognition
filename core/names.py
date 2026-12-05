"""
The learner's own list of personal names / handles from reading material (table name_ja, core/vocab_db.py), step M5 of
.claude/TEXT_INTAKE_PLAN.md. The tagger often gets a name's reading wrong (名井 is みょうい, not ナイ; 紗夏 is さな), so a name is only
"saved" once the learner has confirmed its reading; core.text_intake then recognises it - even a kana handle like ゆべし that the
tagger splits into junk - and keeps it out of the vocabulary list.
"""

from core.vocab_db import getConnection
from core.vocab_store import now


def loadNames(conn=None) -> dict:
    """{surface: {"reading", "note"}} for every saved name."""
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        return {s: {"reading": r, "note": n or "", "split": sp} for s, r, n, sp in
                conn.execute("SELECT surface, reading, note, split FROM name_ja").fetchall()}
    finally:
        if ownConn:
            conn.close()


def listNames() -> list:
    """Every saved name, most recently changed first: [{"surface", "reading", "note", "split"}]."""
    conn = getConnection()
    try:
        return [{"surface": s, "reading": r, "note": n or "", "split": sp} for s, r, n, sp in
                conn.execute("SELECT surface, reading, note, split FROM name_ja ORDER BY updated_at DESC, id DESC").fetchall()]
    finally:
        conn.close()


def saveName(surface: str, reading: str, note: str = "", conn=None, split=None) -> bool:
    """Insert or update a name. Returns True if it is new. A name needs both its written form and a reading. `split` is the
    character offset where it cuts surname | given name, when the learner chose one."""
    surface, reading, note = (surface or "").strip(), (reading or "").strip(), (note or "").strip()
    if not surface or not reading:
        raise ValueError("A name needs its written form and a reading.")
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        ts = now()
        existing = conn.execute("SELECT id FROM name_ja WHERE surface = ?", (surface,)).fetchone()
        if existing:
            conn.execute("UPDATE name_ja SET reading = ?, note = ?, split = ?, updated_at = ? WHERE id = ?",
                         (reading, note, split, ts, existing[0]))
        else:
            conn.execute("INSERT INTO name_ja (surface, reading, note, split, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                         (surface, reading, note, split, ts, ts))
        if ownConn:
            conn.commit()
        return existing is None
    finally:
        if ownConn:
            conn.close()


def deleteName(surface: str) -> bool:
    conn = getConnection()
    try:
        cursor = conn.execute("DELETE FROM name_ja WHERE surface = ?", ((surface or "").strip(),))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()
