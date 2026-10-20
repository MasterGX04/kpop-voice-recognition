"""
Persistent log of the translation quiz (the "Translation quiz" panel in the flashcard window): every graded
attempt is a row in the translation_attempt table of data/vocab_srs.db (schema in core/vocab_db.py), so
"have I tried translating this line, and am I getting better?" can always be answered.

It is a log, never edited: the first attempt stays the first attempt. A lyric line is identified by its
language + group + song + exact text (lyric ids are stored too, but a line is still recognised if its id
is missing).
"""

import json
import time

from core import vocab_db


def _identity(language, group, song, lineText):
    return (language, group or "", song or "", lineText)


def recordAttempt(language, group, song, lyricId, lineText, answer, result, model=None, nowTs=None) -> int:
    """Save one graded attempt (`result` is core.gemini_client.gradeTranslation's dict) and return its id."""
    conn = vocab_db.getConnection()
    try:
        cur = conn.execute(
            "INSERT INTO translation_attempt (language, group_name, song_title, lyric_id, line_text, answer,"
            " score, reference_translation, feedback, missed_json, got_right_json, model, attempted_ts)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (language, group or "", song or "", lyricId, lineText, answer, float(result["score"]),
             result.get("reference_translation"), result.get("feedback"),
             json.dumps(result.get("missed") or [], ensure_ascii=False),
             json.dumps(result.get("got_right") or [], ensure_ascii=False),
             model, int(nowTs if nowTs is not None else time.time())),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def _attemptFromRow(row) -> dict:
    return {
        "id": row[0], "score": row[1], "answer": row[2], "feedback": row[3], "reference": row[4],
        "missed": json.loads(row[5] or "[]"), "gotRight": json.loads(row[6] or "[]"),
        "model": row[7], "attemptedTs": row[8],
    }


def getLineHistory(language, group, song, lineText, limit=50) -> list:
    """Every attempt at this line, oldest first (so a trend reads left to right)."""
    conn = vocab_db.getConnection()
    try:
        rows = conn.execute(
            "SELECT id, score, answer, feedback, reference_translation, missed_json, got_right_json, model,"
            " attempted_ts FROM translation_attempt"
            " WHERE language=? AND group_name=? AND song_title=? AND line_text=?"
            " ORDER BY attempted_ts DESC, id DESC LIMIT ?",
            (*_identity(language, group, song, lineText), limit),
        ).fetchall()
    finally:
        conn.close()
    return [_attemptFromRow(r) for r in reversed(rows)]


def summarize(history: list) -> dict:
    """{"attempts", "first", "last", "best"} for a line's history (all None/0 when never tried)."""
    if not history:
        return {"attempts": 0, "first": None, "last": None, "best": None}
    scores = [a["score"] for a in history]
    return {"attempts": len(scores), "first": scores[0], "last": scores[-1], "best": max(scores)}


def getLineSummary(language, group, song, lineText) -> dict:
    return summarize(getLineHistory(language, group, song, lineText, limit=1000))


def listTriedLines(language=None) -> list:
    """
    One row per distinct line ever attempted, most recently tried first:
    {language, group, song, lineText, attempts, first, last, best, lastTs}. `first`/`last` are the scores
    of the earliest and latest attempt, so `last - first` is the improvement on that line.
    """
    conn = vocab_db.getConnection()
    try:
        where, args = ("WHERE language=?", (language,)) if language else ("", ())
        rows = conn.execute(
            "SELECT language, group_name, song_title, line_text, score, attempted_ts, id"
            f" FROM translation_attempt {where} ORDER BY attempted_ts ASC, id ASC", args,
        ).fetchall()
    finally:
        conn.close()

    lines = {}
    for lang, group, song, text, score, ts, _id in rows:
        entry = lines.setdefault((lang, group, song, text), {
            "language": lang, "group": group, "song": song, "lineText": text,
            "attempts": 0, "first": score, "last": score, "best": score, "lastTs": ts})
        entry["attempts"] += 1
        entry["last"] = score
        entry["best"] = max(entry["best"], score)
        entry["lastTs"] = ts
    return sorted(lines.values(), key=lambda e: e["lastTs"], reverse=True)


def getProgress(language=None) -> dict:
    """
    Overall picture for the progress dialog: how many lines and attempts so far, the average of every line's
    first attempt vs. its latest (over lines tried at least twice, so the comparison is fair), and the lines.
    """
    lines = listTriedLines(language)
    repeated = [e for e in lines if e["attempts"] >= 2]
    avg = lambda values: round(sum(values) / len(values), 1) if values else None
    return {
        "linesTried": len(lines),
        "attempts": sum(e["attempts"] for e in lines),
        "retriedLines": len(repeated),
        "avgFirst": avg([e["first"] for e in repeated]),
        "avgLast": avg([e["last"] for e in repeated]),
        "avgBest": avg([e["best"] for e in lines]),
        "lines": lines,
    }
