"""
Name readings from JMnedict (data/jmnedict/names.sqlite, built by data/jmnedict/build_index.py), step M6 of .claude/TEXT_INTAKE_PLAN.md.

Japanese names can be read almost any way ("whatever it wants"), and the dictionary has no frequency data, so a written form like 南 has
15 possible readings. This module ranks them and says why, finds where a full name splits into surname | given name, and searches the
other way (type "myoui" or "みょうい", get the written names read that way). It never decides for the learner: it only orders the list.

Ranking of one candidate reading for a written form (score = sum, higher first):
  entry type fits the slot       surname slot: surname +4 / a particular person +1 / unclassified +0.5;  given slot: given names +4 (same)
  how many entries list it       +1.5 * log2(1 + n), capped at +3.5 (JMnedict repeats a reading when several people / places use it)
  how common the reading is      +0.6 * log2(1 + spellings), capped at +3: the number of different written names that carry this
  as a name                      reading as a surname (surname slot) or given name (given slot) - みな is a very common name reading,
                                 さとい a rare one. This is what orders readings that are all equally valid for the kanji
  made of the kanji's own        up to +3 x the share of kanji whose part of the reading is an on'yomi, kun'yomi (stem) or nanori
  readings                       reading of that kanji (KANJIDIC2), allowing the usual voicing (川 かわ -> がわ)
  the tagger already says so     +1 when it equals UniDic's reading (a hint, never trusted on its own)
  the learner already saved it   +10
"""

import json
import math
import os
import sqlite3

from core.romaji import toHiraganaQuery

_HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_HERE, "..", "data", "jmnedict", "names.sqlite")
_NANORI_PATH = os.path.join(_HERE, "..", "data", "kanjidic2", "nanori.json")

# bit values of names.sqlite `types` (must match data/jmnedict/build_index.py)
SURNAME, FEMALE, MALE, GIVEN, PERSON, UNCLASS = 1, 2, 4, 8, 16, 32
_GIVEN_ANY = FEMALE | MALE | GIVEN
TYPE_LABELS = [(SURNAME, "surname"), (FEMALE, "female given name"), (MALE, "male given name"), (GIVEN, "given name"),
               (PERSON, "name of a particular person"), (UNCLASS, "unclassified name")]

TAGGER_BONUS = 1.0                 # swept 0-3 on the 16 manga-example halves: top-1 10/16 without it, 11/16 from 0.5 up - kept small so a wrong tagger guess cannot win alone
_MAX_SPLIT_CHARS = 10
_NO_CANDIDATE_PENALTY = -6.0

_nanori = None
_kanjiReadings = None


def typeLabels(mask: int) -> list:
    return [label for bit, label in TYPE_LABELS if mask & bit]


def isAvailable(dbPath: str = None) -> bool:
    return os.path.exists(dbPath or DB_PATH)


def _connect(dbPath: str = None):
    path = os.path.abspath(dbPath or DB_PATH)
    return sqlite3.connect("file:" + path.replace("\\", "/") + "?mode=ro", uri=True)


def _isKanji(ch: str) -> bool:
    return 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF or ch in "々〆ヶ"


def _hira(text: str) -> str:
    return "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in text)


# ---- the kanji's own readings (for "is this reading made of readings its kanji really have") ----

def _loadReadingData():
    global _nanori, _kanjiReadings
    if _kanjiReadings is None:
        from core.kanji_reference import _loadKanjiReadings
        _kanjiReadings = _loadKanjiReadings()
    if _nanori is None:
        try:
            with open(_NANORI_PATH, "r", encoding="utf-8") as f:
                _nanori = json.load(f)
        except (OSError, ValueError):
            _nanori = {}


_VOICED = {"か": "が", "き": "ぎ", "く": "ぐ", "け": "げ", "こ": "ご", "さ": "ざ", "し": "じ", "す": "ず", "せ": "ぜ", "そ": "ぞ",
           "た": "だ", "ち": "ぢ", "つ": "づ", "て": "で", "と": "ど", "は": "ば", "ひ": "び", "ふ": "ぶ", "へ": "べ", "ほ": "ぼ"}
_HALF_VOICED = {"は": "ぱ", "ひ": "ぴ", "ふ": "ぷ", "へ": "ぺ", "ほ": "ぽ"}


def _chunksOf(ch: str) -> set:
    """Every hiragana chunk a kanji can stand for in a name: on'yomi, kun'yomi stems, nanori, plus voiced forms (かわ -> がわ)."""
    _loadReadingData()
    chunks = set()
    entry = _kanjiReadings.get(ch) or {}
    for on in entry.get("on", []):
        chunks.add(_hira(on).strip("-"))
    for kun in entry.get("kun", []):
        kun = _hira(kun).strip("-")
        chunks.add(kun.split(".")[0])
        chunks.add(kun.replace(".", ""))
    for n in _nanori.get(ch, []):
        chunks.add(_hira(n).strip("-"))
    chunks.discard("")
    for chunk in list(chunks):
        if chunk[0] in _VOICED:
            chunks.add(_VOICED[chunk[0]] + chunk[1:])
        if chunk[0] in _HALF_VOICED:
            chunks.add(_HALF_VOICED[chunk[0]] + chunk[1:])
    return chunks


def explainedShare(kanji: str, reading: str) -> float:
    """0..1: the share of the written form's kanji whose slice of `reading` is a reading that kanji really has. 0 when the reading
    cannot be cut into one slice per character at all (a kana character in the name must equal its own kana)."""
    reading = _hira(reading).replace(" ", "")
    total = sum(1 for c in kanji if _isKanji(c))
    if not total or not reading:
        return 0.0
    NEG = -1
    best = [[NEG] * (len(reading) + 1) for _ in range(len(kanji) + 1)]
    best[0][0] = 0
    for i, ch in enumerate(kanji):
        for j in range(len(reading) + 1):
            cur = best[i][j]
            if cur == NEG:
                continue
            if not _isKanji(ch):
                kana = _hira(ch)
                if reading.startswith(kana, j):
                    best[i + 1][j + len(kana)] = max(best[i + 1][j + len(kana)], cur)
                continue
            for chunk in _chunksOf(ch):
                if reading.startswith(chunk, j):
                    k = j + len(chunk)
                    best[i + 1][k] = max(best[i + 1][k], cur + 1)
            for size in (1, 2, 3):                       # an unexplained slice still lets the rest be judged
                if j + size <= len(reading):
                    best[i + 1][j + size] = max(best[i + 1][j + size], cur)
    final = best[len(kanji)][len(reading)]
    return 0.0 if final == NEG else final / total


# ---- candidates for one written form ----

def _typeScore(types: int, slot: str) -> float:
    if slot == "surname":
        fit = [(SURNAME, 4.0), (PERSON, 1.0), (UNCLASS, 0.5)]
    elif slot == "given":
        fit = [(_GIVEN_ANY, 4.0), (PERSON, 1.0), (UNCLASS, 0.5), (SURNAME, 0.5)]
    else:
        fit = [(SURNAME | _GIVEN_ANY, 3.0), (PERSON, 2.0), (UNCLASS, 0.5)]
    return max([points for mask, points in fit if types & mask] or [0.0])


def _readingPopularity(readings: list, dbPath: str = None) -> dict:
    """{reading: (surname spellings, given-name spellings)} from the reading_pop table (empty if the table is missing)."""
    if not readings:
        return {}
    conn = _connect(dbPath)
    try:
        marks = ",".join("?" * len(readings))
        return {r: (s, g) for r, s, g in conn.execute(
            f"SELECT reading, surname_n, given_n FROM reading_pop WHERE reading IN ({marks})", readings).fetchall()}
    except sqlite3.OperationalError:
        return {}
    finally:
        conn.close()


def candidates(kanji: str, slot: str = "any", taggerReading: str = "", savedReading: str = "", dbPath: str = None) -> list:
    """
    Ranked readings for one written name: [{"reading", "score", "types": [labels], "n", "why": [short reasons]}], best first.
    `slot` is "surname", "given" or "any". `taggerReading` (UniDic's guess) and `savedReading` (the learner's own) only add to the
    score. Returns [] when the dictionary file is missing or the form is unknown.
    """
    if not kanji or not isAvailable(dbPath):
        return []
    conn = _connect(dbPath)
    try:
        rows = conn.execute("SELECT reading, types, n FROM name_entry WHERE kanji = ?", (kanji,)).fetchall()
    finally:
        conn.close()
    tagger = _hira(taggerReading or "").replace(" ", "")
    saved = _hira(savedReading or "").replace(" ", "")
    pops = _readingPopularity([r for r, _, _ in rows], dbPath)
    out = []
    for reading, types, n in rows:
        score, why = 0.0, []
        fit = _typeScore(types, slot)
        score += fit
        labels = typeLabels(types)
        why.append(labels[0] if labels else "name")
        pop = min(3.5, 1.5 * math.log2(1 + n))
        score += pop
        if n > 1:
            why.append(f"{n} entries")
        pop = pops.get(reading, (0, 0))
        spellings = pop[0] if slot == "surname" else pop[1] if slot == "given" else pop[0] + pop[1]
        if spellings > 1:
            score += min(3.0, 0.6 * math.log2(1 + spellings))
            if spellings >= 20:
                why.append("common name reading")
        share = explainedShare(kanji, reading)
        score += 3.0 * share
        if share >= 0.999:
            why.append("fits its kanji")
        elif share > 0:
            why.append("partly fits its kanji")
        if tagger and tagger == reading:
            score += TAGGER_BONUS
            why.append("tagger agrees")
        if saved and saved == reading:
            score += 10.0
            why.append("your saved reading")
        out.append({"reading": reading, "score": round(score, 2), "types": labels, "n": n, "why": why})
    out.sort(key=lambda c: (-c["score"], -c["n"], c["reading"]))
    return out


# ---- surname | given-name split ----

def splits(surface: str, taggerSplit: int = None, hints: dict = None, limit: int = 5, perPart: int = 8,
           dbPath: str = None) -> list:
    """
    Where a written full name can be cut into surname | given name, best first. Japanese names do not always cut where you would
    expect (名井 | 南, not 名 | 井南), so every cut point is tried and scored by how well each side is a known surname / given name.
    Each option: {"split": cut index or None (= the whole thing is one name), "surname", "given", "surnameCandidates",
    "givenCandidates", "reading" (best surname + " " + best given), "score"}. `taggerSplit` is where UniDic cut it, if it did, and
    `hints` {written part: UniDic's reading} lets a half that is one of its tokens say what the tagger thinks it is read.
    """
    hints = hints or {}
    surface = (surface or "").strip()
    if not surface or len(surface) > _MAX_SPLIT_CHARS or not isAvailable(dbPath):
        return []
    options = []
    for k in range(1, len(surface)):
        left, right = surface[:k], surface[k:]
        lc = candidates(left, "surname", taggerReading=hints.get(left, ""), dbPath=dbPath)
        rc = candidates(right, "given", taggerReading=hints.get(right, ""), dbPath=dbPath)
        score = (lc[0]["score"] if lc else _NO_CANDIDATE_PENALTY) + (rc[0]["score"] if rc else _NO_CANDIDATE_PENALTY)
        if len(left) == 1:
            score -= 1.0                                  # one-character surnames exist but are rare
        if len(left) > 3:
            score -= 0.5
        if len(right) > 3:
            score -= 0.5
        if taggerSplit == k:
            score += 3.0
        if not lc and not rc:
            continue
        options.append({"split": k, "surname": left, "given": right, "surnameCandidates": lc[:perPart],
                        "givenCandidates": rc[:perPart], "score": round(score, 2)})
    whole = candidates(surface, "any", taggerReading=hints.get(surface, ""), dbPath=dbPath)
    if whole:
        options.append({"split": None, "surname": surface, "given": "", "surnameCandidates": whole[:perPart],
                        "givenCandidates": [], "score": round(whole[0]["score"] - 1.0, 2)})
    options.sort(key=lambda o: -o["score"])
    for o in options:
        parts = [(o["surnameCandidates"] or [{}])[0].get("reading"), (o["givenCandidates"] or [{}])[0].get("reading")]
        o["reading"] = " ".join(p for p in parts if p)
    return options[:limit]


# ---- search by reading ----

def searchByReading(query: str, limit: int = 40, dbPath: str = None) -> dict:
    """
    Which written names are read like this? `query` may be hiragana, katakana or romaji ("myoui"). Returns
    {"query", "hiragana", "results": [{"kanji", "reading", "types", "n", "exact"}]}: exact readings first, then names that START with it,
    each group by how many entries list the pair.
    """
    hira = toHiraganaQuery(query)
    result = {"query": query, "hiragana": hira, "results": []}
    if not hira or not isAvailable(dbPath):
        return result
    conn = _connect(dbPath)
    try:
        exact = conn.execute("SELECT kanji, reading, types, n FROM name_entry WHERE reading = ? ORDER BY n DESC, kanji LIMIT ?",
                             (hira, limit)).fetchall()
        prefix = []
        if len(exact) < limit:
            escaped = hira.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            prefix = conn.execute(
                "SELECT kanji, reading, types, n FROM name_entry WHERE reading LIKE ? ESCAPE '\\' AND reading != ? "
                "ORDER BY n DESC, length(reading), kanji LIMIT ?", (escaped + "%", hira, limit - len(exact))).fetchall()
    finally:
        conn.close()
    for exactFlag, rows in ((True, exact), (False, prefix)):
        for kanji, reading, types, n in rows:
            result["results"].append({"kanji": kanji, "reading": reading, "types": typeLabels(types), "n": n, "exact": exactFlag})
    return result
