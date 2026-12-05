"""
Sentence matcher: give flashcard words that have no sentence (the JLPT-level cards from core/level_loader.py) example sentences, and
attach sentences the learner writes themselves. Selection rules: core/sentence_bank.py.

Two sources, both stored as ordinary occurrences (so the card, the cloze quiz and the grammar panel treat them like any line):
  Tatoeba        group "Sentences", song "Tatoeba"       - up to `perWord` per card, only for cards with fewer than `fillTo` occurrences
  Your own       group "Sentences", song "My sentences"  - from data/sentences/own_sentences.txt, attached to EVERY card whose word they contain
The English goes in table sentence_translation (keyed by the occurrence's lyric_id: "tat-<Tatoeba id>" / "own-<hash>"). Both lines have no
audio timing (start/end chunk NULL) - spoken audio is a separate step.

    venv/Scripts/python.exe -X utf8 -m core.sentence_matcher [--apply] [--per 3] [--fill-to 1] [--level N4]
    venv/Scripts/python.exe -X utf8 -m core.sentence_matcher --own [--apply]
Without --apply nothing is written (preview). Re-running is safe: an occurrence is never duplicated.
"""

import hashlib
import json
import os
import sys

from core import jlpt_levels, sentence_bank, vocab_store_ja
from core.vocab_db import getConnection

GROUP = "Sentences"
SONG_TATOEBA = "Tatoeba"
SONG_OWN = "My sentences"
OWN_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sentences", "own_sentences.txt")


def _cards(conn) -> list:
    """[{id, lemma, reading, gloss, have}] for every Japanese card; `have` = how many occurrences it already has."""
    rows = conn.execute(
        """SELECT v.id, v.lemma, v.lemma_reading, v.meaning_json,
                  (SELECT COUNT(*) FROM vocab_occurrence_ja o WHERE o.vocab_ja_id = v.id)
           FROM vocab_ja v ORDER BY v.id""").fetchall()
    out = []
    for vid, lemma, reading, meaningJson, have in rows:
        try:
            gloss = (json.loads(meaningJson or "null") or {}).get("gloss") or []
        except ValueError:
            gloss = []
        out.append({"id": vid, "lemma": lemma, "reading": reading, "gloss": gloss[0] if gloss else None, "have": have})
    return out


def _store(conn, card, group, song, lyricId, ja, en, attribution):
    isNew = vocab_store_ja.addOccurrence(card["id"], group, song, [], ja, lyricId, None, None, conn=conn)
    if en:
        conn.execute("INSERT OR REPLACE INTO sentence_translation (lyric_id, english, attribution) VALUES (?, ?, ?)",
                     (lyricId, en, attribution))
    return isNew


def attachTatoeba(apply=False, perWord=3, fillTo=1, level=None, conn=None) -> dict:
    """
    Give each card with fewer than `fillTo` occurrences up to `perWord` Tatoeba sentences. `level` ("N4") limits it to words of that
    JLPT level. Returns {"cards": cards considered, "matched": cards that got sentences, "sentences": occurrences added,
    "noMatch": [lemma]}.
    """
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    result = {"cards": 0, "matched": 0, "sentences": 0, "noMatch": []}
    try:
        for card in _cards(conn):
            if card["have"] >= fillTo:
                continue
            if level and jlpt_levels.getVocabLevel(card["lemma"], card["reading"]) != level:
                continue
            result["cards"] += 1
            rows = sentence_bank.candidatesFor(card["lemma"], card["reading"], card["gloss"], limit=perWord)
            if not rows:
                result["noMatch"].append(card["lemma"])
                continue
            result["matched"] += 1
            for row in rows:
                lyricId = f"tat-{row['id']}"
                if apply:
                    _store(conn, card, GROUP, SONG_TATOEBA, lyricId, row["ja"], row["en"], f"Tatoeba #{row['id']}")
                result["sentences"] += 1
        if apply and ownConn:
            conn.commit()
    finally:
        if ownConn:
            conn.close()
    return result


def redoTatoeba(apply=False, perWord=3, conn=None) -> dict:
    """
    Re-pick the Tatoeba sentences already on cards with the current ranking (kanji before kana, core/sentence_bank.rankOf). A card is
    only touched when it has Tatoeba occurrences and nothing else, and its old sentences are removed only when new ones were found.
    Returns {"cards", "changed", "unchanged", "noMatch"}.
    """
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    result = {"cards": 0, "changed": 0, "unchanged": 0, "noMatch": 0}
    try:
        for card in _cards(conn):
            old = conn.execute("SELECT lyric_id FROM vocab_occurrence_ja WHERE vocab_ja_id = ? AND song_title = ?",
                               (card["id"], SONG_TATOEBA)).fetchall()
            if not old or len(old) != card["have"]:
                continue   # no Tatoeba sentences, or the card also has song / own / pasted lines: leave it alone
            result["cards"] += 1
            rows = sentence_bank.candidatesFor(card["lemma"], card["reading"], card["gloss"], limit=perWord)
            if not rows:
                result["noMatch"] += 1
                continue
            if {f"tat-{r['id']}" for r in rows} == {o[0] for o in old}:
                result["unchanged"] += 1
                continue
            result["changed"] += 1
            if apply:
                conn.execute("DELETE FROM vocab_occurrence_ja WHERE vocab_ja_id = ? AND song_title = ?", (card["id"], SONG_TATOEBA))
                for row in rows:
                    _store(conn, card, GROUP, SONG_TATOEBA, f"tat-{row['id']}", row["ja"], row["en"], f"Tatoeba #{row['id']}")
        if apply and ownConn:
            conn.commit()
    finally:
        if ownConn:
            conn.close()
    return result


def readOwnSentences(path=OWN_PATH) -> list:
    """[(ja, en or None)] from the learner's file: one sentence per line, English optional after a TAB, '#' starts a comment."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ja, _, en = line.partition("\t")
            out.append((ja.strip(), en.strip() or None))
    return out


def attachOwn(apply=False, path=OWN_PATH, sentences=None, conn=None) -> dict:
    """
    Attach the learner's own sentences (`sentences` = [(ja, en)] overrides the file) to every card whose word they contain. Returns
    {"sentences": count read, "attached": occurrences added or already present, "unmatched": [ja with no card]}.
    """
    import fugashi
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    sentences = readOwnSentences(path) if sentences is None else sentences
    result = {"sentences": len(sentences), "attached": 0, "unmatched": []}
    try:
        cards = _cards(conn)
        byLemma = {}
        for card in cards:
            byLemma.setdefault(card["lemma"], []).append(card)
        tagger = fugashi.Tagger()
        for ja, en in sentences:
            hit = []
            for lemma, reading, isName in sentence_bank.contentWords(tagger, ja):
                if isName:
                    continue
                hit += byLemma.get(lemma, [])
                # a kana card (いじめる) also matches the same word written with kanji, when the dictionary agrees (see sentence_bank)
                for card in byLemma.get(reading, []):
                    if card not in hit and sentence_bank._firstGloss(lemma, reading) == card["gloss"]:
                        hit.append(card)
            if not hit:
                result["unmatched"].append(ja)
                continue
            lyricId = "own-" + hashlib.sha1(ja.encode("utf-8")).hexdigest()[:12]
            for card in hit:
                if apply:
                    _store(conn, card, GROUP, SONG_OWN, lyricId, ja, en, "own sentence")
                result["attached"] += 1
        if apply and ownConn:
            conn.commit()
    finally:
        if ownConn:
            conn.close()
    return result


def getTranslation(lyricId, conn=None):
    """English for an occurrence's lyric_id from sentence_translation, or None."""
    if not lyricId:
        return None
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        row = conn.execute("SELECT english FROM sentence_translation WHERE lyric_id = ?", (lyricId,)).fetchone()
        return row[0] if row else None
    finally:
        if ownConn:
            conn.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    apply = "--apply" in args

    def _opt(name, default, cast):
        return cast(args[args.index(name) + 1]) if name in args else default
    if "--redo" in args:
        print(json.dumps(redoTatoeba(apply=apply, perWord=_opt("--per", 3, int))))
    elif "--own" in args:
        r = attachOwn(apply=apply)
        print(json.dumps({k: (v if isinstance(v, int) else len(v)) for k, v in r.items()}, ensure_ascii=False))
        print("unmatched:", " | ".join(r["unmatched"][:20]))
    else:
        r = attachTatoeba(apply=apply, perWord=_opt("--per", 3, int), fillTo=_opt("--fill-to", 1, int), level=_opt("--level", None, str))
        print(json.dumps({k: (v if isinstance(v, int) else len(v)) for k, v in r.items()}, ensure_ascii=False))
        print("no match:", " ".join(r["noMatch"][:60]))
