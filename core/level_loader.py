"""
JLPT level loader: turn every word of a JLPT level (data/jlpt/levels.json, via core.jlpt_levels) into a flashcard,
without typing anything. Cards are made exactly like lyric / text-intake cards (vocab_store_ja.upsertVocab, keyed by lemma), so
a lyric or a pasted sentence that later contains the word attaches to the same card instead of duplicating it.

A card made here has NO occurrence (no sentence yet): sentences come later (Tatoeba matcher, text intake, lyrics).

How a listed word becomes a card entry (resolveEntry):
  1. The list writes alternatives as "いい/よい" - each side is its own word. A trailing する is dropped when the rest is a word
     on its own (あいさつする -> 挨拶), matching how the tagger lemmatises lyrics.
  2. If the tagger reads the word as ONE token, use its entry as-is. That is what a lyric would produce, so the lemma matches
     (うれしい -> 嬉しい, the list's kana spelling becomes the dictionary's kanji lemma) and the card merges with any lyric card.
  3. Otherwise (the tagger splits it: お土産 = 御 + 土産; or drops it as grammar: いただく) build the entry directly from the
     listed spelling with a JMdict reading and meaning. No JMdict hit -> reported as unresolved, never guessed.

CLI (read-only unless --apply):  venv/Scripts/python.exe -X utf8 -m core.level_loader N4 [--apply] [--limit 20]
"""

import json
import os
import re
import sys

from core import jlpt_levels
from core.kanji_reference import (
    _analyzeToken, _containsKanji, _katakanaToHiragana, _loadJmdictIndex, classifyReading, getMandarinPinyin,
    lookupChineseCognate, lookupJapaneseMeaning, resolveContextReading,
)
from core import vocab_store_ja
from core.vocab_db import getConnection

LEVELS = ("N5", "N4", "N3", "N2", "N1")


def listLevelWords(level: str) -> list:
    """Spellings of every word on `level`, in list order, "a/b" alternatives split, duplicates removed."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    out, seen = [], set()
    for listed, lv in jlpt_levels._loadLevels()["vocab"].items():
        if lv != level:
            continue
        for alt in re.split(r"[/\s、,]+", listed):     # the list also writes "見る 観る" and "より、ほう"
            alt = alt.strip()
            if alt and alt not in seen:
                seen.add(alt)
                out.append(alt)
    return out


def _kanaMeaning(word: str):
    """(reading, meaning) for a word JMdict stores without kanji, or (None, None)."""
    from core.expressions import _loadKana
    kana = _loadKana()
    for table in ("kanaOnly", "usuallyKana"):
        records = kana.get(table, {}).get(word)
        if records:
            sense = records[0]["senses"][0]
            return records[0]["readings"][0], {"status": "found", "pos": sense["pos"], "gloss": sense["gloss"]}
    return None, None


def _directEntry(word: str):
    """Entry built from the listed spelling itself (step 3), or None when JMdict has nothing for it."""
    if _containsKanji(word):
        records = _loadJmdictIndex().get(word)
        if not records:
            return None
        reading = _katakanaToHiragana(records[0]["readings"][0])
        meaning = lookupJapaneseMeaning(word, reading)
    else:
        reading, meaning = _kanaMeaning(word)
        if reading is None:
            return None
        reading = _katakanaToHiragana(word if word == reading else reading)
    category = classifyReading(word, reading)
    cognate = lookupChineseCognate(word) if category in ("onyomi", "mixed") else None
    return {"surface": word, "reading": reading, "lemma": word, "lemmaReading": reading, "category": category,
            "chineseCognate": cognate, "japaneseMeaning": meaning, "mandarinPinyin": getMandarinPinyin(word, cognate)}


def resolveEntry(spelling: str, have=()):
    """
    A core.kanji_reference.analyzeSelection-shaped entry for one listed spelling, or None (see module docstring).
    `have` = lemmas already in the DB. A word the book writes in kana that the tagger lemmatises to a (often rare) kanji form
    (いじめる -> 苛める, おもちゃ -> 玩具) keeps the book's kana spelling - unless that kanji lemma already has a card (a lyric made
    it), in which case the kanji entry is returned so the caller merges with it.
    """
    word = spelling.strip()
    candidates = [word]
    if word.endswith("する") and len(word) > 2:
        candidates.insert(0, word[:-2])
    for cand in candidates:
        tokens = resolveContextReading(cand, 0, len(cand))
        if len(tokens) == 1:
            entry = _analyzeToken(tokens[0])
            if (entry.get("japaneseMeaning") or {}).get("status") != "found":
                continue
            if _containsKanji(entry["lemma"]) and not _containsKanji(cand) and entry["lemma"] not in have:
                direct = _directEntry(cand)
                if direct is not None:
                    return direct
            if _containsKanji(entry["lemma"]):
                # The book writes うれしい / あかちゃん in kana, so the tagger's surface is kana. A card with no lyric behind it has
                # no reason to show that: display the kanji lemma (a lyric that later uses it keeps its own surface per occurrence).
                entry = dict(entry, surface=entry["lemma"])
            return entry
    return _directEntry(word)


def loadLevel(level: str, apply: bool = False, limit=None, conn=None) -> dict:
    """
    Make a card for every word of `level` that has none. With apply=False nothing is written (preview). `limit` stops after that
    many new cards (for a trial). Returns {"level", "total", "added": [lemma], "existing": [lemma], "unresolved": [spelling]}.
    Re-running is safe: an existing lemma is left untouched (upsertVocab would refresh its analysis, so existing words are
    skipped here to keep manual meaning edits and review progress out of the way).
    """
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    words = listLevelWords(level)
    result = {"level": level, "total": len(words), "added": [], "existing": [], "unresolved": []}
    try:
        have = {r[0] for r in conn.execute("SELECT lemma FROM vocab_ja")}
        for word in words:
            if limit is not None and len(result["added"]) >= limit:
                break
            if word in have:
                result["existing"].append(word)
                continue
            entry = resolveEntry(word, have)
            if entry is None:
                result["unresolved"].append(word)
            elif entry["lemma"] in have:
                result["existing"].append(entry["lemma"])
            else:
                if apply:
                    vocab_store_ja.upsertVocab(entry, conn=conn)
                have.add(entry["lemma"])
                result["added"].append(entry["lemma"])
        if apply and ownConn:
            conn.commit()
    finally:
        if ownConn:
            conn.close()
    return result


# Where JMdict's frequency data picks an odd spelling, the one actually seen in print.
KANJI_FORM_OVERRIDES = {"おかげ": "お陰", "おかしい": "可笑しい", "すり": "掏摸", "なるほど": "成る程", "これから": "此れから"}


def _kanjiFormFor(reading: str, gloss) -> str:
    """The kanji spelling JMdict gives a kana word: same reading AND same first meaning (so うまい "skillful" is never 甘い), the most
    common one first (priority.json: common flag, then frequency band), else the first listed. "" when there is none."""
    priority = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "jmdict", "priority.json"), encoding="utf-8"))
    found = []
    for headword, entries in _loadJmdictIndex().items():
        if not _containsKanji(headword):
            continue
        for e in entries:
            if reading in e["readings"] and e["senses"] and gloss in e["senses"][0]["gloss"][:1]:
                nf = (priority.get(headword) or [None, 0])
                found.append((0 if nf[1] else 1, nf[0] if nf[0] is not None else 99, headword))
                break
    return min(found)[2] if found else ""


def kanjifyKanaCards(apply: bool = False, conn=None) -> list:
    """
    Rename kana-spelled cards to their kanji form (おもちゃ -> 玩具), for a reader who finds kanji easier than kana. Only cards with no
    lyric behind them (a lyric card's lemma is the tagger's), never katakana loanwords, and only when the kanji form is not already a
    card (that would be a merge). The card keeps its id, so review progress stays. Returns [(old, new)].
    """
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        have = {r[0] for r in conn.execute("SELECT lemma FROM vocab_ja")}
        rows = conn.execute(
            """SELECT v.id, v.lemma, v.lemma_reading, v.meaning_json FROM vocab_ja v WHERE v.surface_locked = 0 AND NOT EXISTS
               (SELECT 1 FROM vocab_occurrence_ja o WHERE o.vocab_ja_id = v.id AND o.group_name != 'Sentences')""").fetchall()
        done = []
        for vid, lemma, reading, meaningJson in rows:
            if _containsKanji(lemma) or all("゠" <= c <= "ヿ" for c in lemma) or reading != lemma:
                continue   # kanji already, a katakana word, or a card whose reading is not its own spelling (a tagger mistake)
            gloss = ((json.loads(meaningJson or "null") or {}).get("gloss") or [None])[0]
            kanji = KANJI_FORM_OVERRIDES.get(lemma) or (_kanjiFormFor(lemma, gloss) if gloss else "")
            if not kanji or kanji in have:
                continue
            entry = _directEntry(kanji)
            if entry is None:
                continue
            done.append((lemma, kanji))
            if apply:
                cognateForm, status, pinyin, glossJson = vocab_store_ja._cognateColumns(entry)
                conn.execute(
                    """UPDATE vocab_ja SET lemma=?, surface=?, category=?, cognate_form=?, cognate_status=?, cognate_pinyin=?,
                       cognate_gloss_json=?, mnemonic_pinyin_json=?, updated_at=? WHERE id=?""",
                    (kanji, kanji, entry.get("category"), cognateForm, status, pinyin, glossJson,
                     json.dumps(entry.get("mandarinPinyin")), vocab_store_ja.now(), vid))
        if apply and ownConn:
            conn.commit()
        return done
    finally:
        if ownConn:
            conn.close()


def fixKanaSurfaces(apply: bool = False, conn=None) -> list:
    """
    Repair for cards made before resolveEntry set the surface: a kanji lemma displayed in kana (赤ちゃん shown as あかちゃん) whose
    only occurrences are made-up example sentences (group "Sentences") or none. Lyric cards are left alone - their kana is what the
    song wrote - and so are surfaces the user locked. Returns the lemmas changed (or that would be).
    """
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        rows = conn.execute(
            """SELECT v.id, v.lemma, v.surface FROM vocab_ja v WHERE v.surface_locked = 0 AND NOT EXISTS
               (SELECT 1 FROM vocab_occurrence_ja o WHERE o.vocab_ja_id = v.id AND o.group_name != 'Sentences')""").fetchall()
        fixed = [(vid, lemma) for vid, lemma, surface in rows if _containsKanji(lemma) and not _containsKanji(surface or "")]
        if apply:
            conn.executemany("UPDATE vocab_ja SET surface = lemma WHERE id = ?", [(vid,) for vid, _ in fixed])
            if ownConn:
                conn.commit()
        return [lemma for _, lemma in fixed]
    finally:
        if ownConn:
            conn.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--kanjify" in args:
        print(" ".join(f"{a}->{b}" for a, b in kanjifyKanaCards(apply="--apply" in args)))
        sys.exit(0)
    if "--fix-surfaces" in args:
        print("surface -> kanji lemma:", " ".join(fixKanaSurfaces(apply="--apply" in args)))
        sys.exit(0)
    level =next((a for a in args if a in LEVELS), "N4")
    cap = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    summary = loadLevel(level, apply="--apply" in args, limit=cap)
    print(json.dumps({k: (v if isinstance(v, int) or k == "level" else len(v)) for k, v in summary.items()}, ensure_ascii=False))
    print("unresolved:", " ".join(summary["unresolved"]))
    print("sample added:", " ".join(summary["added"][:30]))
