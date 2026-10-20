"""
Running right / wrong counts per grammar point for the Grammar quiz (.claude/QUIZ_SUITE_PLAN.md, M5). Deliberately not
scheduled with FSRS yet: a grammar point (the causative, the て-form) is not a vocab word, and the quiz should be used for a
while before deciding how grammar ought to be spaced. This just remembers where the learner is weak.
"""

import time
from typing import Optional

from core import verb_chain
from core.vocab_db import getConnection


def labelFor(point: str) -> str:
    return verb_chain.OP_LABELS.get(point) or verb_chain.TERMINAL_LABELS.get(point) or point


def record(points: list, correct: bool, nowTs: Optional[int] = None) -> None:
    """Count one answer against every grammar point the question exercised."""
    if not points:
        return
    ts = int(nowTs if nowTs is not None else time.time())
    column = "n_right" if correct else "n_wrong"
    conn = getConnection()
    try:
        for point in dict.fromkeys(points):      # each point once per question, order kept
            conn.execute(
                f"""INSERT INTO grammar_tally (point, {column}, last_ts) VALUES (?, 1, ?)
                    ON CONFLICT(point) DO UPDATE SET {column} = {column} + 1, last_ts = excluded.last_ts""",
                (point, ts),
            )
        conn.commit()
    finally:
        conn.close()


def stats() -> list:
    """[{point, label, right, wrong, total, accuracy}] weakest first (lowest accuracy, then most attempts)."""
    conn = getConnection()
    try:
        rows = conn.execute("SELECT point, n_right, n_wrong, last_ts FROM grammar_tally").fetchall()
    finally:
        conn.close()
    out = []
    for point, right, wrong, lastTs in rows:
        total = right + wrong
        out.append({"point": point, "label": labelFor(point), "right": right, "wrong": wrong, "total": total,
                    "accuracy": right / total if total else None, "lastTs": lastTs})
    out.sort(key=lambda r: (r["accuracy"] if r["accuracy"] is not None else 1.0, -r["total"]))
    return out
