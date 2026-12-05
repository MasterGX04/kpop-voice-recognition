"""
Furigana (the small kana above kanji) for a line of Japanese: [{"text", "ruby"}] segments, `ruby` None for anything that
needs none. Built from the same tagger readings as the romanizer (core.japanese_utils), so 今日 gets きょう and 行く gets
い over 行 only: the okurigana (the kana after the kanji) is split off and never repeated above itself.

The page draws each segment as <ruby>text<rt>ruby</rt></ruby>.
"""

import re

from core import japanese_utils as ju

_KANJI = re.compile(r"[一-鿿㐀-䶿々〆ヶ]")
_RUNS = re.compile(r"([一-鿿㐀-䶿々〆ヶ]+)|([^一-鿿㐀-䶿々〆ヶ]+)")


def _hiragana(text: str) -> str:
    return ju._katakanaToHiragana(ju._expandLongVowelMark(text))


def _perKanji(kanji: str, reading: str):
    """[(char, kana)] giving each kanji of the run its own part of `reading` (入場 -> 入にゅう 場じょう), so each kana block can
    sit centered over its own character instead of one long block stretching the word. Only when the readings can be split
    ONE way from the kanji dictionary; irregular or sound-changed readings (今日 きょう, 学校 がっこう) come back None and stay
    one block over the whole run."""
    if len(kanji) < 2:
        return None
    try:
        from core import distractors
        found = distractors._segmentations(kanji, reading)
    except Exception:
        return None
    splits = {tuple(core for _ci, _kind, core, _okuri in seg) for seg in found}
    if len(splits) != 1:
        return None
    cores = next(iter(splits))
    return list(zip(kanji, cores)) if len(cores) == len(kanji) else None


def _splitWord(surface: str, reading: str) -> list:
    """[(text, ruby|None)] for one word: kanji runs get their slice of `reading`, the kana between them are left plain.
    Falls back to the whole word over the whole reading when the kana do not line up with it."""
    runs = [(m.group(1) is not None, m.group(0)) for m in _RUNS.finditer(surface)]
    if all(not isKanji for isKanji, _ in runs):
        return [(surface, None)]
    pattern = "".join("(.+?)" if isKanji else re.escape(_hiragana(text)) for isKanji, text in runs)
    match = re.fullmatch(pattern, reading)
    if not match:
        return [(surface, reading)]
    out, group = [], 1
    for isKanji, text in runs:
        if isKanji:
            each = _perKanji(text, match.group(group))
            out.extend(each if each else [(text, match.group(group))])
            group += 1
        else:
            out.append((text, None))
    return out


def sliceSegments(segments: list, start: int, end: int) -> list:
    """The part of `segments` covering characters [start, end) of the text they spell. A segment cut by either edge keeps its
    characters but loses its kana: its reading was worked out for the whole word and would be wrong for a fragment."""
    out, pos = [], 0
    for seg in segments:
        a, b = pos, pos + len(seg["text"])
        pos = b
        if b <= start or a >= end:
            continue
        if a >= start and b <= end:
            out.append(dict(seg))
        else:
            out.append({"text": seg["text"][max(start, a) - a:min(end, b) - a], "ruby": None})
    return out


def rubySegments(text: str) -> list:
    """Furigana for `text` (one line, or several joined by newlines: a newline comes back as its own plain segment)."""
    text = ju.normalizeVariantKanji(ju.stripAll(text or ""))
    out = []
    for lineNo, line in enumerate(text.split("\n")):
        if lineNo:
            out.append({"text": "\n", "ruby": None})
        words = list(ju._getTagger()(line)) if line.strip() else []
        for i, word in enumerate(words):
            surface = word.surface
            lead = getattr(word, "white_space", "")
            if lead:
                out.append({"text": lead, "ruby": None})
            if not _KANJI.search(surface):
                out.append({"text": surface, "ruby": None})
                continue
            reading = _hiragana(ju._rawTokenReading(word, words[i - 1] if i else None,
                                                    words[i + 1] if i + 1 < len(words) else None))
            if not reading or reading == surface:
                out.append({"text": surface, "ruby": None})
                continue
            for part, ruby in _splitWord(surface, reading):
                out.append({"text": part, "ruby": ruby})
    return out
