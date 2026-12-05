"""
Starred forms for the Grammar quiz: the learner marks a FORM (not a word) such as "if I don't do it" = negative + conditional,
and the quiz then asks that form more often (or only that form), across all their verbs and adjectives.
A form is identified by core.verb_chain.formKey(ops, terminal).
"""

import time
from typing import Optional

from core import verb_chain
from core.vocab_db import getConnection


def starredKeys() -> set:
    conn = getConnection()
    try:
        return {r[0] for r in conn.execute("SELECT form_key FROM grammar_starred")}
    finally:
        conn.close()


def setStarred(ops, terminal: str, starred: bool, nowTs: Optional[int] = None) -> None:
    key = verb_chain.formKey(tuple(ops or ()), terminal)
    conn = getConnection()
    try:
        if starred:
            conn.execute("INSERT OR IGNORE INTO grammar_starred (form_key, starred_ts) VALUES (?, ?)",
                         (key, int(nowTs if nowTs is not None else time.time())))
        else:
            conn.execute("DELETE FROM grammar_starred WHERE form_key = ?", (key,))
        conn.commit()
    finally:
        conn.close()


def listStarred() -> list:
    """[{key, ops, terminal, label}] newest first."""
    conn = getConnection()
    try:
        rows = conn.execute("SELECT form_key FROM grammar_starred ORDER BY starred_ts DESC, form_key").fetchall()
    finally:
        conn.close()
    out = []
    for (key,) in rows:
        opsPart, terminal = key.split("|", 1)
        ops = [o for o in opsPart.split("+") if o]
        out.append({"key": key, "ops": ops, "terminal": terminal, "label": verb_chain.formLabel(ops, terminal)})
    return out


def formChoices() -> dict:
    """What the 'add a form' picker offers: {helpers: [{key, label}], endings: [{key, label}]}. A helper is optionally followed
    by a negative; the picker builds ops from them (a combination a word cannot take is simply never asked for it)."""
    helpers = [{"key": k, "label": verb_chain.OP_LABELS[k]} for k in verb_chain.OP_LABELS if k != "negative"]
    endings = [{"key": k, "label": v} for k, v in verb_chain.TERMINAL_LABELS.items()]
    return {"helpers": helpers, "endings": endings}
