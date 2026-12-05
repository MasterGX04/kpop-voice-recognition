"""
Expression merge for Add text (see .claude/TEXT_INTAKE_PLAN.md, "expressions"): UniDic cuts many everyday expressions into pieces
that teach nothing on their own (たった今 -> たった + 今, もう直ぐ -> もう + 直ぐ, 今にも -> 今 + に + も). When 2-4 adjacent tokens
spell a JMdict entry, parseSentence() turns them into ONE word whose lemma is the expression, written in kanji when it is usually
written that way (もうすぐ -> もう直ぐ, このごろ -> この頃).

Data: data/jmdict/index.json (kanji spelling -> entries; core.kanji_reference) and data/jmdict/kana.json (entries with NO kanji
spelling, built by data/jmdict/build_kana.py), plus data/jmdict/priority.json to rank spellings.
CLI: venv/Scripts/python.exe -X utf8 -m core.expressions "もうすぐ" [reading]
"""

import json
import os
import sys

from core.kanji_reference import (
    _analyzeToken, _isKanji, _katakanaToHiragana, _loadJmdictIndex, classifyReading, getMandarinPinyin, lookupChineseCognate,
    lookupJapaneseMeaning,
)
from core.japanese_utils import tokenReading
from core.jlpt_levels import getKanjiLevel, getVocabLevel

_JMDICT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "jmdict")
_MAX_RUN = 4
_HONORIFICS = {"さん", "ちゃん", "くん", "君", "様", "さま", "氏", "殿"}
# A run needs a real word in it; a run of only particles / auxiliaries (では, でも) is grammar glue, not an expression to learn.
_CONTENT_POS1 = {"名詞", "代名詞", "副詞", "動詞", "形容詞", "連体詞", "接頭辞", "感動詞", "形状詞", "接続詞"}
# Tokens an expression cannot start with: they hang on the word before (降り|そう|だ, 来|られ|る).
_DEPENDENT_POS1 = {"助詞", "助動詞", "接尾辞", "補助記号", "記号", "空白"}
_DEPENDENT_POS2 = {"助動詞語幹"}

_kana = None
_priority = None
_readingIndex = None


def _loadKana() -> dict:
    global _kana
    if _kana is None:
        with open(os.path.join(_JMDICT, "kana.json"), "r", encoding="utf-8") as f:
            _kana = json.load(f)
    return _kana


def _loadPriority() -> dict:
    global _priority
    if _priority is None:
        with open(os.path.join(_JMDICT, "priority.json"), "r", encoding="utf-8") as f:
            _priority = json.load(f)
    return _priority


def _entriesByReading() -> dict:
    """reading -> {entry id: [kanji spelling, ...]} over every JMdict entry (built once from index.json, ~0.5 s). An entry's id is its
    reading list + first gloss: index.json repeats one entry under each of its kanji spellings, and this folds them back together."""
    global _readingIndex
    if _readingIndex is None:
        index = {}
        for spelling, records in _loadJmdictIndex().items():
            for record in records:
                entryId = (tuple(record["readings"]), tuple(record["senses"][0]["gloss"]))
                for reading in record["readings"]:
                    index.setdefault(reading, {}).setdefault(entryId, []).append(spelling)
        _readingIndex = index
    return _readingIndex


def _isHiragana(text: str) -> bool:
    return bool(text) and all("ぁ" <= ch <= "ゟ" or ch == "ー" for ch in text)


def _rank(spelling: str) -> tuple:
    """Lower is better: a common-tagged spelling, then a better frequency band, then fewer kanji (この頃 over 此の頃)."""
    pri = _loadPriority().get(spelling)
    common = pri[1] if pri else 0
    band = pri[0] if pri and pri[0] is not None else 99
    return (-common, band, sum(_isKanji(ch) for ch in spelling), len(spelling))


_EVERYDAY_LEVELS = {"N5", "N4", "N3", "N2"}
# Old pronoun spellings JMdict lists but modern text writes in kana (何処 どこ, 何時 いつ, 其の その, 此の この, 如何 どう).
_RARE_PRONOUN_KANJI = ("何処", "何時", "何故", "何方", "何れ", "其", "此", "彼", "如何")


def _isCommon(form: str) -> bool:
    pri = _loadPriority().get(form)
    return bool(pri and pri[1])


def _isEverydaySpelling(spelling: str) -> bool:
    """Common-tagged in JMdict, or built only from kanji of JLPT level N2 or easier. Rules out 其れでは / 是から / 成る可く, which
    exist in JMdict but nobody writes, while keeping もう直ぐ (直 is N3)."""
    kanji = [ch for ch in spelling if _isKanji(ch)]
    if any(part in spelling for part in _RARE_PRONOUN_KANJI):
        return False
    return bool(kanji) and (_isCommon(spelling) or all(getKanjiLevel(ch) in _EVERYDAY_LEVELS for ch in kanji))


def _band(form: str) -> int:
    pri = _loadPriority().get(form)
    return pri[0] if pri and pri[0] is not None else 99


def chooseSpelling(kana: str, spellings: list, known: dict):
    """The spelling to store a kana-typed expression under, or None to keep it in kana. One the learner already has a card for wins
    (so a known 此の頃 is not duplicated as この頃). Otherwise a kana form that is itself common stays kana when it is clearly more frequent than
    the kanji spelling; the old pronoun spellings (何時も, 其の儘) are never offered at all. Else the best-ranked everyday spelling (もう直ぐ, この頃)."""
    status = (known or {}).get("status", {})
    for spelling in spellings:
        if spelling in status:
            return spelling
    everyday = [s for s in spellings if _isEverydaySpelling(s)]
    if not everyday:
        return None
    best = min(everyday, key=_rank)
    if _isCommon(kana) and _band(best) > _band(kana):
        return None
    return best


def _allSpellings(reading: str):
    entries = _entriesByReading().get(reading)
    return [sp for spellings in entries.values() for sp in spellings] if entries else None


def lookupMeaningByReading(reading: str) -> dict:
    """lookupJapaneseMeaning() for a word that has no kanji spelling to look up (もう, さっき). Same return shape. Kana-only JMdict
    entries first, then entries "usually written in kana" (とうとう = 到頭 "finally", not the homophone 等々 "et cetera"); else the
    best-ranked kanji entry that lists this reading."""
    entries = _kanaEntries(reading)
    if entries:
        sense = entries[0]["senses"][0]
        return {"status": "found", "pos": sense["pos"], "gloss": sense["gloss"]}
    spellings = _allSpellings(reading)
    if spellings:
        best = min(spellings, key=_rank)
        return lookupJapaneseMeaning(best, reading)
    return {"status": "not_found"}


def _kanaEntries(reading: str) -> list:
    kana = _loadKana()
    return kana["kanaOnly"].get(reading) or [e for e in kana["usuallyKana"].get(reading, []) if any(_isEverydaySpelling(k) for k in e["kanji"])]


def _trustedKanaMeaning(reading: str):
    """The meaning of `reading` written in kana, only when the text can be taken to mean ONE word: a kana-only JMdict entry, or an
    entry "usually written in kana" that has an everyday spelling (到頭 for とうとう; not 槻 for つき), or a sound only one word has. None for a sound shared by several words with no
    such favourite (つき: 月 / 付き / 突き ...) - guessing there is how とうとう became 等々 "et cetera"."""
    entries = _kanaEntries(reading)
    if entries:
        return entries[0]["senses"][0]["gloss"][:3]
    if len(_entriesByReading().get(reading, {})) == 1:      # one word owns the sound (やっと): nothing to guess
        found = lookupMeaningByReading(reading)
        return found["gloss"][:3] if found["status"] == "found" else None
    return None


def spellingOptions(reading: str, current: str = None, limit: int = 14) -> list:
    """Every way to write the sound `reading` (a dictionary-form hiragana reading), for the "spelling..." picker of Add text:
    [{"lemma", "gloss", "kana", "everyday", "current"}]. The kana word first, then one row per JMdict spelling - entries where this is
    the word's main reading before those where it is an old second reading (机 lists つき), everyday spellings (common-tagged / N2-or-easier
    kanji) before rare ones - each with the meaning of ITS entry, so つき shows 月 "Moon", 付き "furnished with", 突き "thrust" side by
    side and the learner picks the one the text means."""
    rows = []
    for spellings in _entriesByReading().get(reading, {}).values():
        for spelling in dict.fromkeys(spellings):
            record = next((r for r in _loadJmdictIndex()[spelling] if reading in r["readings"]), None)
            if record is None:
                continue
            meaning = lookupJapaneseMeaning(spelling, reading)
            rows.append({"lemma": spelling, "gloss": (meaning.get("gloss") or [])[:3] if meaning.get("status") == "found" else [],
                         "kana": False, "everyday": _isEverydaySpelling(spelling), "current": spelling == current,
                         "_secondary": record["readings"][0] != reading})
    rows = [r for r in rows if r["everyday"] or not r["_secondary"]]
    rows.sort(key=lambda r: (r["_secondary"], not r["everyday"], _rank(r["lemma"])))
    for r in rows:
        del r["_secondary"]
    kana = {"lemma": reading, "gloss": _trustedKanaMeaning(reading) or [], "kana": True, "everyday": True, "current": reading == current}
    return [kana] + rows[:limit]


def findExpression(surface: str, reading: str, known: dict = None):
    """
    {"lemma", "reading", "meaning"} if `surface` (the tokens' concatenated text) is a JMdict word, else None. `reading` is the tokens'
    reading in hiragana: it picks between homograph entries, and for a kana surface it must equal the surface (the learner typed it).
    A kanji-bearing surface keeps its own spelling; an all-hiragana one is moved to its best kanji spelling (see chooseSpelling).
    """
    index = _loadJmdictIndex()
    if surface in index:
        records = index[surface]
        record = next((r for r in records if reading in r["readings"]), records[0])
        return {"lemma": surface, "reading": reading if reading in record["readings"] else record["readings"][0],
                "meaning": lookupJapaneseMeaning(surface, reading)}
    if not _isHiragana(surface):
        return None
    if surface in _loadKana()["kanaOnly"]:      # JMdict has no kanji spelling for it at all (ところで, ありがとう)
        return {"lemma": surface, "reading": surface, "meaning": lookupMeaningByReading(surface)}
    entries = _entriesByReading().get(surface, {})
    if len(entries) != 1:           # none, or homophones (どうか = 同化 / 如何か): the text's word cannot be told from the kana - do not guess
        return None
    spellings = next(iter(entries.values()))
    lemma = surface if surface in (known or {}).get("status", {}) else chooseSpelling(surface, list(dict.fromkeys(spellings)), known)
    if lemma is None:
        return {"lemma": surface, "reading": surface, "meaning": lookupMeaningByReading(surface)}
    return {"lemma": lemma, "reading": surface, "meaning": lookupJapaneseMeaning(lemma, surface)}


def _mergeable(run, surface: str, reading: str) -> bool:
    first = run[0].feature
    if first.pos1 in _DEPENDENT_POS1 or getattr(first, "pos2", None) in _DEPENDENT_POS2:
        return False
    if any(t.feature.pos1 in ("補助記号", "記号", "空白") for t in run):
        return False
    if not any(t.feature.pos1 in _CONTENT_POS1 for t in run):
        return False
    # An honorific belongs to the name before it (name handling), never to an expression. Other suffixes are part of compounds (運転手).
    if any(t.surface in _HONORIFICS for t in run):
        return False
    if first.pos1 == "接頭辞" and not getVocabLevel(surface, reading):       # お + 母, ご + 家族: the polite prefix is not part of the word
        return False
    # A conjugated word that JMdict also lists as a phrase (来た "here it comes", しまった) or whose stem is a noun there (夢見て) is
    # still just an inflection of the verb: the run may not end on an inflected verb / adjective, or on an auxiliary after one.
    last = run[-1].feature
    if last.pos1 in ("動詞", "形容詞") and not str(getattr(last, "cForm", "") or "").startswith(("終止", "連体")):
        return False
    if last.pos1 == "助動詞" and any(t.feature.pos1 in ("動詞", "形容詞") for t in run[:-1]):
        return False
    if run[-1].surface in ("は", "が", "を"):      # 今日は何か: the topic / subject marker, not the greeting 今日は
        return False
    # noun + に / で / と ... is a phrase of the sentence (上に本), not a word, even when JMdict has an adverb spelled the same -
    # unless it is a word the JLPT lists teach as one (これから, それで, できるだけ, ほど).
    if len(run) == 2 and run[-1].feature.pos1 == "助詞" and not getVocabLevel(surface, reading):
        return False
    return True


def mergeAt(tokens: list, spans: list, i: int, blocked: set, known: dict = None):
    """Longest run of 2-4 unclaimed, touching tokens starting at tokens[i] that is a JMdict word: (n, analysis) - `analysis` has the
    same keys as core.kanji_reference._analyzeToken (so vocab_store_ja.upsertVocab takes it) - or None."""
    for n in range(min(_MAX_RUN, len(tokens) - i), 1, -1):
        idx = range(i, i + n)
        if any(j in blocked for j in idx) or any(spans[j][1] != spans[j + 1][0] for j in range(i, i + n - 1)):
            continue
        run = tokens[i:i + n]
        surface = "".join(t.surface for t in run)
        reading = _katakanaToHiragana("".join(tokenReading(t) for t in run))
        if not _mergeable(run, surface, reading):
            continue
        found = findExpression(surface, reading, known)
        if found:
            lemma, lemmaReading = found["lemma"], found["reading"]
            category = classifyReading(lemma, lemmaReading)
            cognate = lookupChineseCognate(lemma) if category in ("onyomi", "mixed") else None
            return n, {
                "surface": surface, "reading": reading, "lemma": lemma, "lemmaReading": lemmaReading, "category": category,
                "chineseCognate": cognate, "japaneseMeaning": found["meaning"], "mandarinPinyin": getMandarinPinyin(lemma, cognate),
            }
    return None


if __name__ == "__main__":
    text = sys.argv[1]
    print(findExpression(text, sys.argv[2] if len(sys.argv) > 2 else text))
