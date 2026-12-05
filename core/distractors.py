"""
Distractor engine for the multiple-choice quizzes (.claude/QUIZ_SUITE_PLAN.md, M1). Wrong answers have to be
plausible but never also correct, so every candidate is tagged with the strategy that produced it (shown after the
answer as a teaching note) and passes a validity guard before it is returned. Japanese only for now; any other
language returns [] rather than guessing.

Two kinds of question:
  "word"    answer = a lemma (cloze / reading->word). Candidates come from JMdict's common words: same part of speech
            and JLPT level ("posLevel"), a shared kanji ("sharedKanji"), optionally same-reading words ("homophone",
            opt-in because a homophone is a second right answer unless the prompt shows the meaning).
  "reading" answer = a hiragana reading of context["surface"] (kanji -> reading). Candidates are the confusions a
            Mandarin reader actually makes: another on'yomi/kun'yomi of one kanji ("kanjiReading"), a dropped or
            added long vowel ("longVowel"), a dropped or added small tsu ("sokuon") and a toggled voicing ("voicing").
            Anything that is a real JMdict reading of the same surface is rejected (日本 = にほん AND にっぽん).

A returned list can be shorter than `n`: a thin pool gives fewer options, never junk. Inflection matching for the
cloze (conjugating each distractor to the blank's form) is M2's job, not this module's.
"""

import json
import os
import random
import re
import threading

from core import ja_inflect, jlpt_levels

_DATA = os.path.join(os.path.dirname(__file__), "..", "data")
_JMDICT_PATH = os.path.join(_DATA, "jmdict", "index.json")
_PRIORITY_PATH = os.path.join(_DATA, "jmdict", "priority.json")
_KANJI_PATH = os.path.join(_DATA, "kanjidic2", "readings.json")

_MAX_NF_BAND = 30   # nf01-nf30 = the ~15,000 most frequent words; rarer ones make unfair "who knows this" options
_LEVEL_RANK = {"N5": 0, "N4": 1, "N3": 2, "N2": 3, "N1": 4}

WORD_STRATEGIES = ("sharedKanji", "posLevel")
READING_STRATEGIES = ("kanjiReading", "naiveReading", "similarSound", "longVowel", "sokuon", "voicing")

_STOP = {"to", "a", "an", "the", "of", "be", "or", "and", "in", "on", "for", "with", "one's", "oneself", "something",
         "someone", "e.g.", "etc.", "esp.", "as", "at", "by", "it", "that", "from", "up", "off", "out"}


# --- data (lazy, loaded once) ---

_jmdict = None
_priority = None
_kanjiData = None
_pool = None
_poolLock = threading.Lock()


def _load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _loadJmdict():
    global _jmdict
    if _jmdict is None:
        _jmdict = _load(_JMDICT_PATH)
    return _jmdict


def _loadPriority():
    global _priority
    if _priority is None:
        _priority = _load(_PRIORITY_PATH)
    return _priority


def _loadKanji():
    global _kanjiData
    if _kanjiData is None:
        _kanjiData = _load(_KANJI_PATH)
    return _kanjiData


# --- small kana / script helpers ---

def _isKanji(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF


def _kanjiOf(text: str) -> list:
    return [c for c in text if _isKanji(c)]


def _isKanaOnly(text: str) -> bool:
    return bool(text) and all(0x3041 <= ord(c) <= 0x30FF for c in text)


def _toHiragana(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in text)


_ROWS = {
    "a": "あかがさざただなはばぱまやらわゃぁ",
    "i": "いきぎしじちぢにひびぴみりぃ",
    "u": "うくぐすずつづぬふぶぷむゆるゅぅ",
    "e": "えけげせぜてでねへべぺめれぇ",
    "o": "おこごそぞとどのほぼぽもよろをょぉ",
}
_VOWEL_OF = {ch: v for v, chars in _ROWS.items() for ch in chars}
_EXTEND = {"e": "い", "o": "う"}   # only the long vowels that real words write this way; あ/い/う extensions read as noise
_SHORTENABLE = {"a": "あ", "i": "い", "u": "う", "e": "いえ", "o": "うお"}   # kana that lengthen the previous mora

_MORA = re.compile(r"[ぁ-ゖー][ゃゅょ]?")

_VOICED = dict(zip("かきくけこさしすせそたちつてとはひふへほ", "がぎぐげござじずぜぞだぢづでどばびぶべぼ"))
_UNVOICED = {v: k for k, v in _VOICED.items()}
_SOKUON_BEFORE = set("かきくけこさしすせそたちつてとぱぴぷぺぽ")


def _moras(reading: str) -> list:
    return _MORA.findall(reading)


def _vowelOf(mora: str):
    return _VOWEL_OF.get(mora[-1])


# --- the common-word pool for the "word" kind ---

_VERB_TAG_PREFIXES = ("Godan", "Ichidan", "Kuru", "Yodan", "Nidan", "suru verb - special", "su verb", "zuru")


def _posClass(posTags: list) -> str:
    # A word is a verb only if JMdict gives it a conjugation class. Transitivity tags alone don't count: suru-nouns
    # such as 直進 carry "intransitive verb" and "suru verb - included" but are nouns in a sentence.
    if any(t.startswith(_VERB_TAG_PREFIXES) or "zuru verb" in t for t in posTags):
        return "verb"
    joined = " ".join(posTags)
    if "adjective (keiyoushi)" in joined:
        return "i-adj"
    if "adjectival nouns" in joined:
        return "na-adj"
    if "adverb" in joined:
        return "adverb"
    # Function words are not nouns: a conjunction (何故なら) among nouns is a giveaway, and the reverse. Each gets its own bucket.
    for tag, name in (("conjunction", "conjunction"), ("particle", "particle"), ("interjection", "interjection"),
                      ("pronoun", "pronoun"), ("counter", "counter"), ("prefix", "affix"), ("suffix", "affix"),
                      ("expressions", "expression"), ("pre-noun adjectival", "adnominal")):
        if tag in joined:
            return name
    return "noun"


def _glossTokens(glosses: list) -> set:
    tokens = set()
    for g in glosses[:2]:
        for t in re.findall(r"[a-z']+", g.lower()):
            if t not in _STOP and len(t) > 2:
                tokens.add(t)
    return tokens


def _describe(headword: str, entry: dict) -> dict:
    sense = entry["senses"][0]
    reading = entry["readings"][0]
    return {"lemma": headword, "reading": reading, "pos": _posClass(sense["pos"]),
            "gloss": list(sense["gloss"][:3]), "level": jlpt_levels.getVocabLevel(headword, reading),
            "conj": ja_inflect.convType(sense["pos"], headword), "kana": not _kanjiOf(headword)}


def _isJapaneseWord(text: str) -> bool:
    """Kanji or kana only (no ASCII, punctuation, or the 〃/々 marks), so kana-only words are poolable too."""
    return bool(text) and all(_isKanji(c) or (0x3041 <= ord(c) <= 0x30FF and c != "・") for c in text)


def _buildPool() -> dict:
    """Common kanji-spelled JMdict words, bucketed for the strategies. Built once (about a second)."""
    jm, pri = _loadJmdict(), _loadPriority()
    words, byKanji, byPosLevel, byReading = [], {}, {}, {}
    for headword, entries in jm.items():
        info = pri.get(headword)
        if info is None or not _isJapaneseWord(headword):
            continue
        nf, common = info
        if not common and (nf is None or nf > _MAX_NF_BAND):
            continue
        word = _describe(headword, entries[0])
        words.append(word)
        for ch in set(_kanjiOf(headword)):
            byKanji.setdefault(ch, []).append(word)
        byPosLevel.setdefault((word["pos"], word["level"], word["kana"]), []).append(word)
        byReading.setdefault(word["reading"], []).append(word)
    return {"words": words, "byKanji": byKanji, "byPosLevel": byPosLevel, "byReading": byReading}


def _getPool() -> dict:
    global _pool
    with _poolLock:   # the app warms this on a thread at startup; a first question must wait, not build a second copy
        if _pool is None:
            _pool = _buildPool()
    return _pool


def warmUp() -> None:
    """Build the pool now (about 3 s) so the first quiz question doesn't pause. Safe to call from a thread."""
    _getPool()


def _answerInfo(lemma: str, context: dict) -> dict:
    entries = _loadJmdict().get(lemma)
    info = _describe(lemma, entries[0]) if entries else {"lemma": lemma, "reading": None, "pos": "noun",
                                                          "gloss": [], "level": jlpt_levels.getVocabLevel(lemma),
                                                          "conj": None, "kana": not _kanjiOf(lemma)}
    info.update({k: v for k, v in (context or {}).items() if k in info and v})
    return info


def _levelClose(a, b) -> bool:
    if a is None or b is None:
        return a is b   # two unlisted words (lyric vocabulary) count as comparable; listed vs unlisted does not
    return abs(_LEVEL_RANK[a] - _LEVEL_RANK[b]) <= 1


def _sameMeaning(answer: dict, cand: dict) -> bool:
    """Validity guard: a candidate that shares a gloss (or most of its key words) with the answer could also fit."""
    if set(answer["gloss"]) & set(cand["gloss"]):
        return True
    a, c = _glossTokens(answer["gloss"]), _glossTokens(cand["gloss"])
    return bool(a and c and len(a & c) / len(a | c) >= 0.34)


def _wordCandidates(strategy: str, answer: dict, rng: random.Random) -> list:
    pool = _getPool()
    if strategy == "sharedKanji":
        seen, found = set(), []
        for ch in _kanjiOf(answer["lemma"]):
            for w in pool["byKanji"].get(ch, ()):
                if w["lemma"] not in seen:
                    seen.add(w["lemma"])
                    found.append((w, f"also uses {ch}"))
    elif strategy == "posLevel":
        found = []
        for (pos, level, kana), ws in pool["byPosLevel"].items():
            if pos == answer["pos"] and kana == answer["kana"] and _levelClose(level, answer["level"]):
                found += [(w, f"same type of word, around {level}" if level else "same type of word")
                          for w in ws]
    elif strategy == "homophone":
        found = [(w, "same reading, different word") for w in pool["byReading"].get(answer["reading"], ())]
    else:
        raise ValueError(f"unknown word strategy {strategy!r}")
    rng.shuffle(found)
    return found


def _wordOk(answer: dict, cand: dict, strategy: str) -> bool:
    lemma = answer["lemma"]
    if strategy != "homophone" and (cand["pos"] != answer["pos"] or abs(len(cand["lemma"]) - len(lemma)) > 2):
        return False   # a noun among verbs, or a very different length, gives the answer away
    if cand["lemma"] == lemma or cand["lemma"] in lemma or lemma in cand["lemma"]:
        return False
    if strategy != "homophone" and cand["reading"] == answer["reading"]:
        return False
    return not _sameMeaning(answer, cand)


# --- reading confusions for the "reading" kind ---

def _segmentations(surface: str, reading: str) -> list:
    """Every way to account for `reading` kanji by kanji: a list of [(index, kind, core, okurigana), ...] where kind
    is 'on' or 'kun', core is the kanji's own reading and okurigana the kana that literally follows it in `surface`."""
    data = _loadKanji()
    results = []

    def walk(ci, ri, acc):
        if ci == len(surface):
            if ri == len(reading):
                results.append(list(acc))
            return
        ch = surface[ci]
        entry = data.get(ch) if _isKanji(ch) else None
        if entry is None:
            return
        for on in entry["on"]:
            hira = _toHiragana(on)
            if reading.startswith(hira, ri):
                walk(ci + 1, ri + len(hira), acc + [(ci, "on", hira, "")])
        for kun in entry["kun"]:
            core, _, okuri = kun.partition(".")
            if not reading.startswith(core, ri):
                continue
            if okuri and surface[ci + 1:ci + 1 + len(okuri)] != okuri:
                continue
            walk(ci + 1 + len(okuri), ri + len(core) + len(okuri), acc + [(ci, "kun", core, okuri)])

    walk(0, 0, [])
    return results


def _kanjiReadingCandidates(surface: str, reading: str) -> list:
    data = _loadKanji()
    out = []
    for seg in _segmentations(surface, reading)[:3]:
        for pos, (ci, kind, text, _okuri) in enumerate(seg):
            entry = data[surface[ci]]
            alts = [(_toHiragana(o), "on") for o in entry["on"]]
            for kun in entry["kun"]:
                core, _, okuri = kun.partition(".")
                if not okuri and kun and len(core) <= 3:   # long kun like ことわり read as noise inside a compound
                    alts.append((core, "kun"))
            for altText, altKind in alts:
                if altText == text:
                    continue
                parts = [core + okuri for _, _, core, okuri in seg]
                parts[pos] = altText + seg[pos][3]
                if altKind == kind:
                    why = f"another {'on' if kind == 'on' else 'kun'}'yomi of {surface[ci]}"
                else:
                    why = f"{surface[ci]} read as {'kun' if altKind == 'kun' else 'on'}'yomi"
                out.append(("".join(parts), why))
    return out


# --- similar-sounding moras (the "similarSound" strategy) ---
# Each kana is consonant row + vowel column. A wrong reading swaps ONE mora for a near neighbour: a close consonant
# (k/t, g/d, s/h, z/d, n/r, n/m, m/b, r/d) with the vowel kept, or a close vowel (a/o, u/o, i/e, i/u) with the
# consonant kept. Voicing pairs (k/g, t/d, s/z, h/b) are the separate "voicing" strategy. Every result is a real
# kana mora, so it always reads as Japanese; moras that can't be swapped cleanly (っ, ん, ー, a long vowel's second
# kana, and anything with a small vowel such as ふぁ) are left alone.
_CONSONANT_ROWS = {
    "k": "かきくけこ", "g": "がぎぐげご", "s": "さしすせそ", "z": "ざじずぜぞ", "t": "たちつてと",
    "d": "だぢづでど", "n": "なにぬねの", "h": "はひふへほ", "b": "ばびぶべぼ", "p": "ぱぴぷぺぽ",
    "m": "まみむめも", "r": "らりるれろ",
}
_VOWEL_INDEX = {"a": 0, "i": 1, "u": 2, "e": 3, "o": 4}
_CLOSE_CONSONANTS = [("k", "t"), ("g", "d"), ("s", "h"), ("z", "d"), ("n", "r"), ("n", "m"), ("m", "b"), ("r", "d")]
_CLOSE_VOWELS = [("a", "o"), ("u", "o"), ("i", "e"), ("i", "u")]
_SMALL_YA = {"ゃ": "ゃ", "ゅ": "ゅ", "ょ": "ょ"}
_KANA_ROW = {kana: (row, i) for row, kanas in _CONSONANT_ROWS.items() for i, kana in enumerate(kanas)}


def _swapMora(kana: str):
    """[(newKana, note)] - kana sounding close to `kana`, each a real mora."""
    if kana not in _KANA_ROW:
        return []
    row, col = _KANA_ROW[kana]
    out = []
    for a, b in _CLOSE_CONSONANTS:
        other = b if row == a else a if row == b else None
        if other:
            out.append((_CONSONANT_ROWS[other][col], "close consonant"))
    vowelOfCol = "aiueo"[col]
    for a, b in _CLOSE_VOWELS:
        other = b if vowelOfCol == a else a if vowelOfCol == b else None
        if other:
            out.append((_CONSONANT_ROWS[row][_VOWEL_INDEX[other]], "close vowel"))
    return out


def _similarSoundCandidates(surface: str, reading: str) -> list:
    moras = _moras(reading)
    # The kana a word writes after its kanji (okurigana, e.g. the える of 甘える) are fixed by the word, so a wrong
    # answer never alters them.
    trailing = 0
    while trailing < len(surface) and not _isKanji(surface[-1 - trailing]) and surface[-1 - trailing] != "々":
        trailing += 1
    movable = len(moras) - (trailing if _kanjiOf(surface) else 0)
    out = []
    for i in range(max(movable, 0)):
        mora = moras[i]
        prevVowel = _vowelOf(moras[i - 1]) if i else None
        if i and prevVowel and mora in _SHORTENABLE[prevVowel]:
            continue                                   # the second half of a long vowel
        if len(mora) == 2 and mora[1] in _SMALL_YA:    # きゃ / しゅ / ちょ: swap the small kana, keep the consonant
            for other in "ゃゅょ":
                if other != mora[1]:
                    out.append(("".join(moras[:i] + [mora[0] + other] + moras[i + 1:]),
                                f"{mora}→{mora[0] + other}: close vowel"))
            continue
        for new, note in _swapMora(mora):
            out.append(("".join(moras[:i] + [new] + moras[i + 1:]), f"{mora}→{new}: {note}"))
    return out



def _naiveReadingCandidates(surface: str, reading: str) -> list:
    """What a learner would guess by reading each kanji on its own and gluing the pieces together (頑張る -> がんちょうる,
    がんはる). This is the realistic wrong answer for words whose real reading is not a sum of per-kanji readings
    (jukujigo like 頑張る / 大人 / 今日), where no per-kanji swap exists. Okurigana written in the word stays as written."""
    import itertools
    data = _loadKanji()
    parts = []
    for i, ch in enumerate(surface):
        if not _isKanji(ch):
            parts.append([(_toHiragana(ch), None)])
            continue
        entry = data.get(ch)
        if not entry:
            return []
        opts = [(_toHiragana(on), f"{ch} as {on}") for on in entry["on"][:2]]
        for kun in entry["kun"][:3]:
            core, _, okuri = kun.partition(".")
            if okuri and surface[i + 1:i + 1 + len(okuri)] != okuri:
                continue   # that kun'yomi's okurigana isn't what the word writes
            if core and len(core) <= 3:
                opts.append((core, f"{ch} as {core}"))
        if not opts:
            return []
        parts.append(opts)
    out = []
    for combo in itertools.islice(itertools.product(*parts), 200):
        text = "".join(t for t, _ in combo)
        if text != reading:
            notes = ", ".join(n for _, n in combo if n)
            out.append((text, f"guessed from the kanji ({notes})"))
    return out


def _longVowelCandidates(reading: str, allowAdd: bool = True) -> list:
    """Shortened long vowels are always plausible (the real reading has one). Added ones only read as real Japanese
    inside on'yomi, so the caller passes allowAdd=False for native (kun) words: あまえいる is an obvious fake."""
    moras, out = _moras(reading), []
    for i in range(1, len(moras)):
        prev, cur = _vowelOf(moras[i - 1]), moras[i]
        if prev and cur in _SHORTENABLE[prev]:
            out.append(("".join(moras[:i] + moras[i + 1:]), "long vowel shortened"))
    for i, m in enumerate(moras if allowAdd else ()):
        v = _vowelOf(m)
        nextIsLong = i + 1 < len(moras) and v and moras[i + 1] in _SHORTENABLE[v]
        if (v in _EXTEND and m not in "っー" and not nextIsLong and i + 1 < len(moras)
                and moras[i + 1] not in ("ん", "っ", "ー")):
            out.append(("".join(moras[:i + 1] + [_EXTEND[v]] + moras[i + 1:]), "long vowel added"))
    return out


def _sokuonCandidates(reading: str) -> list:
    """Real small-tsu words come from an on'yomi final く/き/つ/ち assimilating before a k/s/t/p sound (学校 がくこう ->
    がっこう), so the confusions are that merge undone, or done where it doesn't happen. Never a bare insertion."""
    moras, out = _moras(reading), []
    for i, m in enumerate(moras):
        if m == "っ":
            out.append(("".join(moras[:i] + moras[i + 1:]), "small っ dropped"))
            for full in ("く", "つ"):
                out.append(("".join(moras[:i] + [full] + moras[i + 1:]), f"small っ read as {full}"))
        elif m in "くきつち" and 0 < i < len(moras) - 1 and moras[i + 1][0] in _SOKUON_BEFORE:
            out.append(("".join(moras[:i] + ["っ"] + moras[i + 1:]), "sounds merged into a small っ"))
    return out


def _voicingCandidates(reading: str) -> list:
    moras, out = _moras(reading), []
    for i in range(1, len(moras) - 1):
        first, rest = moras[i][0], moras[i][1:]
        if first in _VOICED:
            out.append(("".join(moras[:i] + [_VOICED[first] + rest] + moras[i + 1:]), "voicing added"))
        elif first in _UNVOICED:
            out.append(("".join(moras[:i] + [_UNVOICED[first] + rest] + moras[i + 1:]), "voicing removed"))
    return out


def _readingCandidates(strategy: str, surface: str, reading: str, rng: random.Random) -> list:
    if strategy == "kanjiReading":
        found = _kanjiReadingCandidates(surface, reading) if _kanjiOf(surface) else []
    elif strategy == "similarSound":
        found = _similarSoundCandidates(surface, reading)
    elif strategy == "naiveReading":
        found = _naiveReadingCandidates(surface, reading) if _kanjiOf(surface) else []
    elif strategy == "longVowel":
        hasOnyomi = any(kind == "on" for seg in _segmentations(surface, reading)[:3] for _, kind, _, _ in seg)
        found = _longVowelCandidates(reading, allowAdd=hasOnyomi)
    elif strategy == "sokuon":
        found = _sokuonCandidates(reading)
    elif strategy == "voicing":
        found = _voicingCandidates(reading)
    else:
        raise ValueError(f"unknown reading strategy {strategy!r}")
    rng.shuffle(found)
    return found


def _validReadings(surface: str, answer: str) -> set:
    valid = {answer}
    for entry in _loadJmdict().get(surface, ()):
        valid.update(entry["readings"])
    return valid


# --- public API ---

def buildDistractors(kind: str, language: str, answer: str, context: dict = None, n: int = 3,
                     rng: random.Random = None, strategies: tuple = None, transform=None) -> list:
    """
    [{"text", "why", "strategy", ...}] - up to `n` plausible wrong answers, never the answer, never duplicates.
    kind "word":    answer = lemma; context may override reading/pos/gloss/level. "word" results also carry
                    "reading" and "gloss".
    kind "reading": answer = hiragana reading; context["surface"] = the kanji spelling it belongs to.
    `strategies` picks and orders the strategies; candidates are drawn round-robin so one source can't dominate.
    `transform` (word kind only): fn(poolWord) -> the text to show, or None to drop the candidate. The cloze uses it to
    inflect each option into the blank's form; a candidate that can't take that form is dropped before selection, so
    the quota is filled from candidates that can.
    Pass a seeded `rng` for reproducible output (tests).
    """
    if language != "Japanese" or n <= 0:
        return []
    rng = rng or random.Random()

    if kind == "word":
        order = strategies or WORD_STRATEGIES
        info = _answerInfo(answer, context)
        shown = (lambda w: transform(w)) if transform else (lambda w: w["lemma"])
        lanes = []
        for strategy in order:
            lane = []
            for w, why in _wordCandidates(strategy, info, rng):
                if _wordOk(info, w, strategy):
                    text = shown(w)
                    if text:
                        lane.append((strategy, w, why, text))
            lanes.append(lane)
        make = lambda strategy, w, why, text: {"text": text, "lemma": w["lemma"], "reading": w["reading"],
                                               "gloss": w["gloss"], "why": why, "strategy": strategy}
        key = lambda strategy, w, why, text: text
    elif kind == "reading":
        order = strategies or READING_STRATEGIES
        answerReading = _toHiragana(answer)
        surface = (context or {}).get("surface", "")
        valid = _validReadings(surface, answerReading)
        lanes = [[(strategy, text, why) for text, why in _readingCandidates(strategy, surface, answerReading, rng)
                  if text not in valid and text] for strategy in order]
        make = lambda strategy, text, why: {"text": text, "why": why, "strategy": strategy}
        key = lambda strategy, text, why: text
    else:
        raise ValueError(f"unknown kind {kind!r}")

    chosen, seen = [], set()
    cursors = [0] * len(lanes)
    while len(chosen) < n and any(c < len(lane) for c, lane in zip(cursors, lanes)):
        for i, lane in enumerate(lanes):
            while cursors[i] < len(lane):
                item = lane[cursors[i]]
                cursors[i] += 1
                if key(*item) not in seen:
                    seen.add(key(*item))
                    chosen.append(make(*item))
                    break
            if len(chosen) >= n:
                break
    return chosen
