"""
Text intake, step M2 (see .claude/TEXT_INTAKE_PLAN.md): write a parsed sentence from any reading material (magazine,
manga, book, web) into the flashcard DB.

Each ordinary word becomes a card (or, if the lemma already has one, just gains an occurrence - a later lyric containing the
same word attaches the same way, since vocab_ja is keyed by lemma). The sentence is stored as an occurrence in the group
"Reading" whose "song" is the source (issue / manga volume / book), with no audio chunks. Names and suffixes are never added.

"Skip card" = the card is created but suspended (the existing suspend flag the study queue already honours), so it can be
un-skipped later and a rescan never revives it. "I already know" = markKnown, the same seed the Review screen uses.
Skip / already-known only apply to words this call creates; an existing card keeps whatever progress it has.
"""

import hashlib

from core import names as namesStore
from core import text_intake, vocab_store, vocab_store_ja
from core.kanji_reference import classifyReading, getMandarinPinyin
from core.vocab_db import getConnection
from core.vocab_store_ja import READING_GROUP

DEFAULT_SOURCE = "Unsorted"


def sentenceId(normalizedText: str) -> str:
    """Stable occurrence id for a sentence, so adding it twice never duplicates its occurrences."""
    return "mag-" + hashlib.sha1(normalizedText.strip().encode("utf-8")).hexdigest()[:12]


def _nameCardEntry(surface: str, reading: str, note: str) -> dict:
    """A vocab_ja entry (core.kanji_reference.analyzeSelection's shape) for a name, so the reading drill can quiz its kanji."""
    try:
        pinyin = getMandarinPinyin(surface, None)
    except Exception:
        pinyin = None
    return {"surface": surface, "lemma": surface, "lemmaReading": reading, "reading": reading,
            "category": classifyReading(surface, reading), "chineseCognate": None, "mandarinPinyin": pinyin,
            "japaneseMeaning": {"status": "found", "pos": ["proper noun"], "gloss": [note or "name"]}}


def addSentence(text: str, source: str = "", skip=(), alreadyKnown=(), known=None, conn=None, names=()) -> dict:
    """
    Parse `text` and store it. `skip` / `alreadyKnown` are lemmas (of words that are new to the DB) to suspend / seed as
    known. `known` is core.known_vocab.loadKnownVocab()'s result (omitted: read from the DB). Pass your own `conn` to
    batch several sentences (you commit); otherwise this opens one, commits and closes.

    `names` = [{"surface", "reading", "note", "card"}]: names the learner confirmed for this text. Each is saved to the names
    list (core.names) and treated as a name in this very parse (so 高巻杏, which the tagger shreds, does not become three word
    cards). With "card" true a reading-only card is made for it too - unless a WORD card already uses that spelling (南 is also a
    word), which is left untouched.

    Returns {"sentenceId", "source", "normalized", "added": [lemma], "attached": [lemma], "skipped": [lemma],
    "markedKnown": [lemma], "ignored": [lemma], "namesSaved": [surface], "nameCards": [surface], "nameCardsSkipped": [surface]}
    - `added` = new cards, `attached` = existing cards that gained this sentence, `ignored` = skip/alreadyKnown requests for
    words that already had a card.
    """
    names = [n for n in (names or ()) if (n.get("surface") or "").strip() and (n.get("reading") or "").strip()]
    ownConn = conn is None
    if ownConn:
        conn = getConnection()
    try:
        saved = namesStore.loadNames(conn)
        saved.update({n["surface"].strip(): {"reading": n["reading"].strip(), "note": (n.get("note") or "").strip(),
                                             "split": n.get("split")} for n in names})
    except Exception:
        saved = {}
    parsed = text_intake.parseSentence(text, known=known, names=saved)
    normalized = parsed["normalized"]
    source = (source or "").strip() or DEFAULT_SOURCE
    lyricId = sentenceId(normalized)
    skip, alreadyKnown = set(skip), set(alreadyKnown)

    result = {"sentenceId": lyricId, "source": source, "normalized": normalized,
              "added": [], "attached": [], "skipped": [], "markedKnown": [], "ignored": [],
              "namesSaved": [], "nameCards": [], "nameCardsSkipped": []}
    try:
        for n in names:
            surface = n["surface"].strip()
            namesStore.saveName(surface, n["reading"], n.get("note") or "", conn=conn, split=n.get("split"))
            result["namesSaved"].append(surface)
            if not n.get("card"):
                continue
            if conn.execute("SELECT 1 FROM vocab_ja WHERE lemma = ?", (surface,)).fetchone():
                result["nameCardsSkipped"].append(surface)
                continue
            vocabId, _ = vocab_store_ja.upsertVocab(_nameCardEntry(surface, n["reading"].strip(), n.get("note") or ""), conn=conn)
            conn.execute("UPDATE vocab_ja SET meaning_locked = 1 WHERE id = ?", (vocabId,))
            vocab_store_ja.addOccurrence(vocabId, READING_GROUP, source, [], normalized, lyricId, None, None, conn=conn)
            result["nameCards"].append(surface)
        skipIds, knownIds = [], []
        for word in parsed["words"]:
            if word["kind"] != "word":
                continue
            lemma = word["lemma"]
            vocabId, isNew = vocab_store_ja.upsertVocab(word["analysis"], conn=conn)
            vocab_store_ja.addOccurrence(vocabId, READING_GROUP, source, [], normalized, lyricId, None, None, conn=conn)
            if isNew:
                result["added"].append(lemma)
                if lemma in alreadyKnown:
                    knownIds.append(vocabId)
                    result["markedKnown"].append(lemma)
                elif lemma in skip:
                    skipIds.append(vocabId)
                    result["skipped"].append(lemma)
            else:
                result["attached"].append(lemma)
                if lemma in skip or lemma in alreadyKnown:
                    result["ignored"].append(lemma)
        if skipIds:
            vocab_store.setSuspended(conn, "srs_card_ja", "vocab_ja_id", skipIds, True)
        if knownIds:
            vocab_store.markKnown(conn, "srs_card_ja", "vocab_ja_id", knownIds)
        if ownConn:
            conn.commit()
    finally:
        if ownConn:
            conn.close()
    return result
