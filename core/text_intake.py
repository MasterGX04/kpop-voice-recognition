"""
Text intake, step M1 (see .claude/TEXT_INTAKE_PLAN.md): parse a pasted Japanese sentence from any reading material
(magazine, manga, book, web) into its words and
say which ones the learner already has. Pure analysis - nothing is written to the flashcard database here (that is M2).

parseSentence() reuses the exact pieces the flashcard app already uses: core.kanji_reference (per-word lemma / reading /
JMdict meaning / Mandarin pinyin), core.grammar_breakdown (the head+tail chunks the Grammar panel shows) and
core.known_vocab (what the DB holds and how far each card has got).
"""

from core import expressions, grammar_breakdown
from core import lemma_overrides
from core import names as namesStore
from core.japanese_utils import isHonorificKun, normalizeVariantKanji, tokenReading
from core.kanji_reference import (
    _analyzeToken, _containsKanji, _hasJapaneseScript, _isKatakanaOnly, _katakanaToHiragana, classifyReading, getMandarinPinyin, isContentWord, lookupChineseCognate, lookupJapaneseMeaning,
    resolveContextReading,
)
from core.known_vocab import loadKnownVocab

# Honorific / name suffixes: not vocabulary, but the signal that the words just before them are a person's name or handle.
_HONORIFICS = {"さん", "ちゃん", "くん", "君", "様", "さま", "氏", "先生", "殿"}
# A "name" typed in kana often tokenizes into junk the tagger believes are symbols / auxiliary verbs (ゆべし -> ゆ + べし).
_JUNK_POS1 = {"記号", "助動詞"}
# Tokens a name before an honorific can be made of (the walk back from さん stops at a particle, verb, punctuation...).
_NAMEISH_POS1 = {"名詞", "記号", "助動詞", "形状詞"}
_MAX_NAME_CHARS = 10


def normalizeText(text: str):
    """(normalized, changes). Chinese-only / old-form kanji are mapped to the Japanese form (晚 -> 晩) so UniDic can read
    them. The mapping is 1:1, so offsets are unchanged; `changes` lists [{"index", "from", "to"}] for the UI to show."""
    normalized = normalizeVariantKanji(text)
    changes = [{"index": i, "from": a, "to": b} for i, (a, b) in enumerate(zip(text, normalized)) if a != b]
    return normalized, changes


def _kindOf(word, prevWord=None) -> str:
    """"suffix" (さん), "name" (tagger's personal-name tag), "proper" (other proper noun: place, company...), or "word".
    君 is a suffix only as the honorific right after a name (田中君); elsewhere it is the pronoun, whatever UniDic tags it."""
    pos1, pos2, pos3 = word.feature.pos1, getattr(word.feature, "pos2", None), getattr(word.feature, "pos3", None)
    if word.surface == "君":
        return "suffix" if isHonorificKun(word, prevWord) else "word"
    if pos1 == "接尾辞":
        return "suffix"
    if pos2 == "固有名詞" and pos3 == "人名":
        return "name"
    if pos2 == "固有名詞":
        return "proper"
    return "word"


def _isKanaWord(lemma: str) -> bool:
    return bool(lemma) and not _containsKanji(lemma) and _hasJapaneseScript(lemma) and not _isKatakanaOnly(lemma)


def _forceLemma(result: dict, target: str) -> dict:
    """`result` (a core.kanji_reference._analyzeToken-shaped dict) re-made for the learner's chosen spelling of the same word: reading
    kept, lemma / category / meaning / cognate / pinyin looked up again for `target` (kana or another kanji spelling)."""
    reading = result["lemmaReading"]
    if _containsKanji(target):
        meaning = lookupJapaneseMeaning(target, reading)
        if meaning.get("status") != "found":
            meaning = expressions.lookupMeaningByReading(reading)
    else:
        reading, meaning = target, expressions.lookupMeaningByReading(target)
    category = classifyReading(target, reading)
    cognate = lookupChineseCognate(target) if category in ("onyomi", "mixed") else None
    return {**result, "lemma": target, "lemmaReading": reading, "category": category, "chineseCognate": cognate,
            "japaneseMeaning": meaning, "mandarinPinyin": getMandarinPinyin(target, cognate)}


def _statusOf(lemma: str, known: dict) -> str:
    """"known" | "learning" | "queued" (see core.known_vocab) | "new" (not in the DB at all)."""
    return known["status"].get(lemma, "new")


def _possibleNameWarnings(tokens) -> list:
    """The ゆべしさん case: kana junk (symbol / auxiliary tokens) right before an honorific is most likely a nickname or
    handle the tagger could not read, not grammar. Returns [{"type": "possibleName", "text", "reason"}]."""
    warnings = []
    for i, word in enumerate(tokens):
        if word.surface not in _HONORIFICS:
            continue
        j = i
        while j > 0 and tokens[j - 1].feature.pos1 in _JUNK_POS1:
            j -= 1
        if j < i:
            text = "".join(t.surface for t in tokens[j:i])
            warnings.append({
                "type": "possibleName", "text": text,
                "reason": f"{text} is followed by {word.surface} but the tagger split it into symbol/auxiliary pieces "
                          f"- probably a name or nickname, not grammar",
            })
    return warnings


def _tokenSpans(tokens) -> list:
    """[(start, end)] character offsets of each token in the text (the tagger drops whitespace into the NEXT token's white_space)."""
    spans, pos = [], 0
    for token in tokens:
        pos += len(token.white_space)
        spans.append((pos, pos + len(token.surface)))
        pos += len(token.surface)
    return spans


def _readingGuess(tokens) -> str:
    """The tagger's reading of a run of tokens, in hiragana. Only a guess: names use readings UniDic does not know."""
    parts = []
    for k, t in enumerate(tokens):
        if k and getattr(tokens[k - 1].feature, "pos4", None) == "姓" and getattr(t.feature, "pos4", None) == "名":
            parts.append(" ")                      # 喜多川 | 祐介: keep surname and given name apart
        parts.append(_katakanaToHiragana(tokenReading(t) or t.surface))
    return "".join(parts)


def _isPersonToken(token) -> bool:
    return getattr(token.feature, "pos2", None) == "固有名詞" and getattr(token.feature, "pos3", None) == "人名"


def _taggerSplit(tokens: list, start: int, starts: list):
    """Offset inside the name where UniDic cut surname | given name (a 姓 token followed by a 名 token), else None."""
    for k in range(1, len(tokens)):
        if getattr(tokens[k - 1].feature, "pos4", None) == "姓" and getattr(tokens[k].feature, "pos4", None) == "名":
            return starts[k] - start
    return None


def _findNames(normalized: str, tokens: list, spans: list, saved: dict) -> list:
    """
    Claim the tokens that make up personal names / handles, in this order (a token belongs to at most one name):
      1. names the learner already saved (exact written form, on token boundaries) - status "saved", their own reading;
      2. a run of tokens right before an honorific (さん, ちゃん, 様, 君...) that begins with a proper noun or holds symbol /
         auxiliary junk the tagger could not read - "honorific" (湊崎紗夏さん, ゆべしさん; お母さん is a plain word, not claimed);
      3. a run of tokens the tagger tags as a personal name (田中 + 里奈 -> 田中里奈) - "tagger".
    Returns [{"start", "end", "tokens": [indices], "surface", "reading", "status", "source", "note"}] in text order. Readings that
    are not saved are guesses, always shown to the learner to check.
    """
    claimed = [None] * len(tokens)
    claims = []

    def claim(indices, status, source, reading=None, note=""):
        for i in indices:
            claimed[i] = len(claims)
        start, end = spans[indices[0]][0], spans[indices[-1]][1]
        claims.append({"start": start, "end": end, "tokens": list(indices), "surface": normalized[start:end],
                       "reading": reading if reading is not None else _readingGuess([tokens[i] for i in indices]),
                       "status": status, "source": source, "note": note,
                       "parts": [{"surface": tokens[i].surface, "reading": _katakanaToHiragana(tokenReading(tokens[i]) or "")}
                                 for i in indices],
                       "split": _taggerSplit([tokens[i] for i in indices], start, [spans[i][0] for i in indices])})

    # 1. saved names, longest first
    for surface in sorted(saved, key=len, reverse=True):
        at = normalized.find(surface)
        while at != -1:
            inside = [i for i, (a, b) in enumerate(spans) if a >= at and b <= at + len(surface)]
            aligned = bool(inside) and spans[inside[0]][0] == at and spans[inside[-1]][1] == at + len(surface)
            if aligned and all(claimed[i] is None for i in inside):
                claim(inside, "saved", "saved", saved[surface]["reading"], saved[surface].get("note", ""))
            at = normalized.find(surface, at + len(surface))

    # 2. runs before an honorific
    for i, token in enumerate(tokens):
        if token.surface not in _HONORIFICS or claimed[i] is not None:
            continue
        j = i
        while (j > 0 and claimed[j - 1] is None and spans[j - 1][1] == spans[j][0]
               and tokens[j - 1].feature.pos1 in _NAMEISH_POS1):
            j -= 1
        run = list(range(j, i))
        if not run or spans[i - 1][1] - spans[j][0] > _MAX_NAME_CHARS:
            continue
        proper = any(getattr(tokens[k].feature, "pos2", None) == "固有名詞" for k in run)
        junk = any(tokens[k].feature.pos1 in _JUNK_POS1 for k in run)
        if proper or junk:
            claim(run, "guess", "honorific")

    # 3. the tagger's personal names (surname + given name sit in one run)
    run = []
    for i in range(len(tokens) + 1):
        token = tokens[i] if i < len(tokens) else None
        person = token is not None and claimed[i] is None and _isPersonToken(token)
        if person and (not run or spans[i][0] == spans[run[-1]][1]):
            run.append(i)
            continue
        if run:
            claim(run, "guess", "tagger")
        run = [i] if person else []
    claims.sort(key=lambda c: c["start"])
    return claims


def parseSentence(text: str, known=None, names=None, overrides=None) -> dict:
    """
    One pasted sentence -> {
      "normalized", "changes"  - the text actually parsed and any variant-kanji fixes (see normalizeText)
      "words"    - one entry per distinct lemma, in sentence order: surface, lemma, reading, category, meaning (gloss list
                   or None), cognate, pinyin, kind ("word" | "name" | "proper" | "suffix"), status
                   ("known" | "learning" | "queued" | "new"), count
      "chunks"   - the Grammar panel's head+tail chunks for the whole sentence
      "warnings" - suspected names the tagger could not read (see _possibleNameWarnings)
      "names"    - personal names / handles found, in text order: surface, reading, status ("saved" = the learner's confirmed
                   reading | "guess" = the tagger's, to be checked), source ("saved" | "honorific" | "tagger"), note, count
    }
    `known` is core.known_vocab.loadKnownVocab()'s result, `names` core.names.loadNames()'s and `overrides`
    core.lemma_overrides.loadOverrides()'s; omitted, the real flashcard DB is read. A word whose lemma has a spelling rule ("use kana" /
    a spelling picked from the list) and was typed in kana comes back under the chosen lemma, with "overriddenFrom" = the lemma
    the tagger gave. The tokens of a name are NOT returned as words; suffixes (さん) still are, with kind "suffix", and are not card candidates.
    """
    if known is None:
        known = loadKnownVocab()
    if names is None:
        try:
            names = namesStore.loadNames()
        except Exception:
            names = {}
    if overrides is None:
        try:
            overrides = lemma_overrides.loadOverrides()
        except Exception:
            overrides = {}
    normalized, changes = normalizeText(text)

    tokens = resolveContextReading(normalized, 0, len(normalized))
    spans = _tokenSpans(tokens)
    claims = _findNames(normalized, tokens, spans, names)
    claimedTokens = {i for c in claims for i in c["tokens"]}
    # 君 right after a name is the honorific くん (田中君), whether the tagger or the learner's list says it is a name.
    afterName = {c["tokens"][-1] + 1 for c in claims
                 if c["tokens"][-1] + 1 < len(tokens) and spans[c["tokens"][-1]][1] == spans[c["tokens"][-1] + 1][0]}

    foundNames, namesBySurface = [], {}
    for c in claims:
        if c["surface"] in namesBySurface:
            namesBySurface[c["surface"]]["count"] += 1
            continue
        entry = {k: c[k] for k in ("surface", "reading", "status", "source", "note", "parts", "split")}
        if c["status"] == "saved" and (names.get(c["surface"]) or {}).get("split"):
            entry["split"] = names[c["surface"]]["split"]       # the cut the learner chose beats the tagger's
        entry["count"] = 1
        namesBySurface[c["surface"]] = entry
        foundNames.append(entry)

    words, byLemma = [], {}
    mergedUntil = 0
    for i, token in enumerate(tokens):
        prevToken = tokens[i - 1] if i else None
        honorificKun = token.surface == "君" and (isHonorificKun(token, prevToken) or i in afterName)
        if i in claimedTokens or i < mergedUntil:
            continue
        merged = expressions.mergeAt(tokens, spans, i, claimedTokens | afterName, known)
        if merged:
            mergedUntil = i + merged[0]
            result = merged[1]
        elif not (_hasJapaneseScript(token.surface)
                  and (_containsKanji(token.surface) or (isContentWord(token) and not _isKatakanaOnly(token.surface)))):
            continue
        else:
            result = _analyzeToken(token)
            if result["japaneseMeaning"].get("status") != "found" and _isKanaWord(result["lemma"]):
                result = {**result, "japaneseMeaning": expressions.lookupMeaningByReading(result["lemmaReading"])}
        overriddenFrom = None
        target = overrides.get(result["lemma"])
        if target and not _containsKanji(result["surface"]):
            overriddenFrom = result["lemma"]
            result = _forceLemma(result, target)
        lemma = result["lemma"]
        if honorificKun:
            lemma = "君(くん)"   # distinct from the pronoun 君 so a card lookup never mixes the two
            result = {**result, "lemmaReading": "くん"}
        if lemma in byLemma:
            byLemma[lemma]["count"] += 1
            continue
        meaning = result["japaneseMeaning"]
        entry = {
            "surface": result["surface"], "lemma": lemma, "reading": result["lemmaReading"],
            "category": result["category"],
            "meaning": meaning.get("gloss") if meaning and meaning.get("status") == "found" else None,
            "cognate": result["chineseCognate"], "pinyin": result["mandarinPinyin"],
            "kind": "suffix" if honorificKun else _kindOf(token, prevToken), "status": _statusOf(lemma, known), "count": 1,
            "overriddenFrom": overriddenFrom,
            "analysis": result,   # the raw core.kanji_reference entry - what vocab_store_ja.upsertVocab stores
        }
        byLemma[lemma] = entry
        words.append(entry)

    return {
        "normalized": normalized, "changes": changes, "words": words,
        "chunks": grammar_breakdown.groupIntoChunks(grammar_breakdown.breakdownLine(normalized)),
        "warnings": _possibleNameWarnings(tokens), "names": foundNames,
    }


def newCandidates(parsed: dict) -> list:
    """The words to offer as new cards: ordinary vocabulary (not names / suffixes) that is not in the DB yet."""
    return [w for w in parsed["words"] if w["kind"] == "word" and w["status"] == "new"]


def _debugDump(text: str) -> str:
    """Everything the Add text screen is built from, as plain text - for bug reports and quick checks:
        python -X utf8 -m core.text_intake "田中里奈さん、ゆべしさんほか 晚夏おしゃれ実例"
    (use venv/Scripts/python.exe; the DB is only READ). Shows what was normalised, each name with its status / source / reading guess
    and the JMnedict-ranked cuts, each word with kind / status / reading / meaning, and the Grammar panel's chunks."""
    from core import name_readings
    parsed = parseSentence(text)
    lines = [f"text parsed: {parsed['normalized']}"]
    for c in parsed["changes"]:
        lines.append(f"  changed {c['from']} (U+{ord(c['from']):04X}) -> {c['to']} (U+{ord(c['to']):04X})")
    lines.append(f"names ({len(parsed['names'])}):")
    for n in parsed["names"]:
        lines.append(f"  {n['surface']}  reading={n['reading']}  status={n['status']}  source={n['source']}  split={n.get('split')}  "
                     f"x{n['count']}  parts={[(p['surface'], p['reading']) for p in n.get('parts', [])]}")
        hints = {p["surface"]: p["reading"] for p in n.get("parts", [])}
        for o in name_readings.splits(n["surface"], taggerSplit=n.get("split"), hints=hints, limit=3):
            top = lambda cands: ", ".join(f"{c['reading']}({c['score']})" for c in cands[:3])
            cut = "no split" if o["split"] is None else f"{o['surname']} | {o['given']}"
            lines.append(f"      cut {cut}  score={o['score']}  -> {top(o['surnameCandidates'])}"
                         + (f"  +  {top(o['givenCandidates'])}" if o["split"] is not None else ""))
    lines.append(f"words ({len(parsed['words'])}):")
    for w in parsed["words"]:
        meaning = "; ".join((w["meaning"] or [])[:2]) or "(no meaning found)"
        lines.append(f"  {w['surface']} -> {w['lemma']}  {w['reading']}  kind={w['kind']}  status={w['status']}  {w['category']}  {meaning}")
    lines.append("grammar chunks: " + " / ".join(c["surface"] + (f" [{c['label']}]" if c.get("label") else "") for c in parsed["chunks"]))
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    print(_debugDump(" ".join(sys.argv[1:]) or sys.stdin.read()))
