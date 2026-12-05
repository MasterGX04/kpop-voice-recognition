"""
Quick "is this song worth working on?" grader for pasted Japanese lyrics (run it with grade_lyrics.bat, or
`python -m core.lyric_grader [lyrics.txt]`).

Everything is plain arithmetic on counts, so the formula below is the whole story - tweak the constants to taste.

  Your flashcard database (core/known_vocab.py) comes first: a word with a graduated card is "known" and a started one
  "learning" (both 1.0), and a harder word whose kanji are all N5-N3 or already in studied words drops one step
  (hard/rare -> mid, mid -> easy) - a Chinese reader can read it even if the JLPT list calls it N1.

  Per unique content word (from the app's tokenizer) the weight is how cheap it is for the user (core/word_difficulty.py
  decides the bucket from the JLPT list AND the word's own form, and the easier of the two wins):
    easy = N5-N3 or a common word made of N5-N3 kanji = 1.0 | CONFIRMED Chinese cognate (any level) = 1.0
    mid (N2, or common with a harder kanji) = 0.65 | hard (N1, or tagged but not common) = 0.35 | rare (no priority
    tag at all: literary / unusual spellings) = 0.2
  wordEase    = average weight over the song's unique words
  repetition  = 1 - uniqueWords / wordTokens            (a chorus-heavy song is easier to absorb)
  EASE  /10   = 10 * (0.75 wordEase + 0.25 repetition)  - how easy the Japanese that IS there is. English never
                                                          makes a song "easier": a 90%-English song is not an easy
                                                          Japanese song, it is barely a Japanese song.

  useful      = unique words that are easy, cognate or mid, plus HALF credit for words already in your flashcards   (words worth a flashcard)
  volume      = min(1, NEW Japanese lines / 40)        (how much new material there is to label / study)
  repeatShare = share of the Japanese lines that repeat an earlier one (a chorus repeated word-for-word is padding,
                not material). A line is a repeat if its Japanese part matches an earlier line exactly, or is 80%+
                similar for lines of 5+ characters (a lightly tweaked chorus). A chorus that really changes each time
                counts as new. WORTH loses up to 2 points for it (a deduction, never a bonus - otherwise a tiny song
                with no repeats would look good). EASE still rewards word repetition (it is easier to absorb).
  japShare    = 1 - English share of the SUNG LENGTH   (English syllables vs Japanese morae - not letters: a kanji is a
                whole word while an English word is many letters, so letters would inflate the English)
  WORTH /10   = 10 * (0.35 min(1, useful/60) + 0.25 volume + 0.20 japShare + 0.20 wordEase) - 2 * repeatShare

  "Is it even a Japanese song?" - if English + Korean is 60% or more of the sung length, or fewer than a third of
  the lines contain any Japanese, the verdict is overridden to NOT REALLY A JAPANESE SONG whatever the scores say.
  (Checked against the 12 Japanese songs in saved_labels: their English share runs 4%-48%.) A third language is
  handled the same way: Korean counts hangul syllables (one block = one sung syllable) and is never graded.

The JLPT levels are the community lists in data/jlpt (see core/jlpt_levels.py): they are patchy (顔 is missing, 決まる
is tagged N1), which is why the word's form (JMdict priority tags + kanji levels) is checked too. Treat the numbers as
a rough guide.
"""

import collections
import difflib
import os
import re
import sys

# --- tweakable knobs ---
_WORD_WEIGHTS = {"known": 1.0, "learning": 1.0, "easy": 1.0, "cognate": 1.0, "mid": 0.65, "hard": 0.35, "rare": 0.2}
_EASE_WEIGHTS = (0.75, 0.25)                # wordEase, repetition
_WORTH_WEIGHTS = (0.35, 0.25, 0.20, 0.20)   # useful, volume, japShare, wordEase
_REPEAT_PENALTY = 2.0                       # points off WORTH (/10) if every Japanese line were a repeat
_NEAR_REPEAT_RATIO = 0.80                   # similarity at which a lightly changed line still counts as a repeat
_NEAR_REPEAT_MIN_CHARS = 5                  # shorter lines must match exactly (short strings match by accident)
_CHORUS_REPEAT_NOTE = 0.35                  # warn when this share of the Japanese lines are repeats
_NOT_JAPANESE_SHARE = 0.60                  # this much English + Korean (of the sung length) = "not really Japanese"
_LOTS_OF_ENGLISH_SHARE = 0.40               # warning note only
_SOME_KOREAN_SHARE = 0.10                   # warning note only
_NOT_JAPANESE_MIN_LINE_SHARE = 1 / 3        # ... or fewer than this share of the lines contain any Japanese
_KNOWN_USEFUL_CREDIT = 0.5                  # a word already in your flashcards is reinforcement, not new material
_FULL_USEFUL_WORDS = 60
_FULL_VOLUME_LINES = 40
_VERDICTS = [(7.5, "YES - worth the effort"), (5.5, "MAYBE - decent, but check the notes"), (0.0, "PROBABLY SKIP")]

_JP_CHAR = re.compile(r"[぀-ヿ一-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
_KATAKANA_RUN = re.compile(r"[ァ-ヺー]{2,}")
_LABEL = re.compile(r"\[[^\]]*\]|【[^】]*】")      # [Jimin/Jungkook], [Verse 1], 【サビ】


def cleanLyrics(text: str) -> list:
    """Non-empty lyric lines with singer / section labels removed and whitespace tidied."""
    lines = []
    for raw in (text or "").splitlines():
        line = _LABEL.sub("", raw).strip()
        if line:
            lines.append(line)
    return lines


_HANGUL = re.compile(r"[가-힣]")                 # one hangul block is one sung syllable
_ENGLISH_WORD = re.compile(r"[A-Za-z']+")
_SMALL_KANA = set("ャュョァィゥェォヮゃゅょぁぃぅぇぉゎ")     # fused into the kana before them, so they add no beat
_KANA = re.compile(r"[ぁ-ゖァ-ヺー]")


def countEnglishSyllables(text: str) -> int:
    """Rough syllable count for the English words in `text`: vowel groups, minus a silent final e (min 1 per word)."""
    total = 0
    for word in _ENGLISH_WORD.findall(text):
        w = word.lower().strip("'")
        if not w:
            continue
        if len(w) > 2 and w.endswith("e") and not re.search(r"[^aeiouy]le$", w):
            w = w[:-1]
        total += max(1, len(re.findall(r"[aeiouy]+", w)))
    return total


def countMorae(kana: str) -> int:
    """Beats in a kana string: every kana counts one except the small ゃゅょ / ぁぃぅぇぉ that fuse with the previous
    one; っ, ん and the long-vowel mark each count."""
    return sum(1 for ch in kana if _KANA.match(ch) and ch not in _SMALL_KANA)


def japaneseMorae(text: str) -> int:
    """Beats of the Japanese-script words in `text`, from the tokenizer's readings (kanji -> kana), so a kanji counts
    as the 2-3 beats it is actually sung as. Needs the app's tokenizer."""
    from core.japanese_utils import getTagger, tokenReading
    total = 0
    for word in getTagger()(text):
        if _JP_CHAR.search(word.surface):
            total += countMorae(tokenReading(word) or word.surface)
    return total


def lineNovelty(jpLines: list) -> dict:
    """How much of the Japanese is new material vs repeats. Only the Japanese part of each line is compared (so
    'your light' vs 'my light' with the same Japanese is a repeat). Returns the counts of fresh lines, exact repeats and
    near repeats, repeatShare, and the most repeated line with its count."""
    keys = ["".join(_JP_CHAR.findall(ln)) for ln in jpLines]
    firstLine = {}
    seen = []
    fresh = exact = near = 0
    for key, line in zip(keys, jpLines):
        if key in firstLine:
            exact += 1
            continue
        isNear = len(key) >= _NEAR_REPEAT_MIN_CHARS and any(
            len(s) >= _NEAR_REPEAT_MIN_CHARS and difflib.SequenceMatcher(None, key, s).ratio() >= _NEAR_REPEAT_RATIO
            for s in seen)
        if isNear:
            near += 1
        else:
            fresh += 1
        firstLine[key] = line
        seen.append(key)
    top = collections.Counter(keys).most_common(1)
    return {
        "freshJpLines": fresh, "exactRepeats": exact, "nearRepeats": near,
        "repeatShare": (exact + near) / len(keys) if keys else 0.0,
        "mostRepeatedCount": top[0][1] if top else 0,
        "mostRepeatedLine": firstLine[top[0][0]] if top else "",
    }


def textStats(lines: list, morae: int) -> dict:
    """Script mix and line counts. The English share compares sung length, not raw characters: English syllables vs
    Japanese morae (`morae` = japaneseMorae() of the lyric). Letters would inflate English, because one kanji is a
    whole word while an English word is many letters."""
    text = "\n".join(lines)
    jp = len(_JP_CHAR.findall(text))
    syllables = countEnglishSyllables(text)
    korean = len(_HANGUL.findall(text))
    total = syllables + korean + morae
    jpLines = [ln for ln in lines if _JP_CHAR.search(ln)]
    noJapanese = [ln for ln in lines if not _JP_CHAR.search(ln)]
    return {
        "lines": len(lines),
        "jpChars": jp,
        "japaneseMorae": morae,
        "englishSyllables": syllables,
        "koreanSyllables": korean,
        "englishShare": syllables / total if total else 0.0,
        "koreanShare": korean / total if total else 0.0,
        "jpLines": len(jpLines),
        "jpLineShare": len(jpLines) / len(lines) if lines else 0.0,
        "uniqueJpLines": len(set(jpLines)),
        "noJapaneseLines": len(noJapanese),             # English and/or Korean only
        **lineNovelty(jpLines),
        "katakanaWords": len(set(_KATAKANA_RUN.findall(text))),
    }


def isConfirmedCognate(entry: dict) -> bool:
    """analyzeSelection() gives every on'yomi word a chineseCognate dict; only status "confirmed" (a real CC-CEDICT
    entry) is a cognate. "not_attested" is a Japan-coined word (和製漢語) with a made-up fallback pinyin. A confirmed
    cognate still may not share the meaning (大丈夫 is a false friend), so it means "easy to recognise", not "known"."""
    return (entry.get("chineseCognate") or {}).get("status") == "confirmed"


def wordStats(entries: list) -> dict:
    """entries = core.kanji_reference.analyzeSelection() output for the whole lyric. Buckets each UNIQUE lemma."""
    from core import known_vocab, word_difficulty
    known = known_vocab.loadKnownVocab()
    buckets = {}
    tokens = 0
    for e in entries:
        tokens += 1
        lemma = e["lemma"]
        if lemma in buckets:
            continue
        result = word_difficulty.classify(lemma, e.get("lemmaReading"), isConfirmedCognate(e), known)
        buckets[lemma] = (result["bucket"], result["level"], e)
    counts = {k: 0 for k in _WORD_WEIGHTS}
    for kind, _, _ in buckets.values():
        counts[kind] += 1
    return {"tokens": tokens, "unique": len(buckets), "counts": counts, "buckets": buckets,
            "knownKanji": len(known["kanji"])}


def nonJapaneseShare(stats: dict) -> float:
    """English + Korean as a share of the sung length (a song can be a mix of three languages)."""
    return stats["englishShare"] + stats.get("koreanShare", 0.0)


def isMostlyNotJapanese(stats: dict) -> bool:
    """True when it is hard to call this a Japanese song at all (see the module docstring)."""
    return (nonJapaneseShare(stats) >= _NOT_JAPANESE_SHARE
            or stats.get("jpLineShare", 1.0) < _NOT_JAPANESE_MIN_LINE_SHARE)


def scoreSong(stats: dict, words: dict) -> dict:
    """The two /10 scores and their ingredients (see the module docstring for the formula)."""
    unique = words["unique"]
    counts = words["counts"]
    notJapanese = isMostlyNotJapanese(stats)
    if not unique:
        return {"ease": 0.0, "worth": 0.0, "wordEase": 0.0, "repetition": 0.0, "useful": 0,
                "notJapanese": notJapanese, "verdict": _verdictFor(0.0, notJapanese, hasKorean(stats))}
    wordEase = sum(_WORD_WEIGHTS[k] * n for k, n in counts.items()) / unique
    repetition = 1 - unique / words["tokens"] if words["tokens"] else 0.0
    useful = (counts["easy"] + counts["cognate"] + counts["mid"]
              + _KNOWN_USEFUL_CREDIT * (counts.get("known", 0) + counts.get("learning", 0)))
    volume = min(1.0, stats["freshJpLines"] / _FULL_VOLUME_LINES)
    japShare = 1 - nonJapaneseShare(stats)

    wE, wR = _EASE_WEIGHTS
    ease = 10 * (wE * wordEase + wR * repetition)
    wU, wVol, wJ, wW = _WORTH_WEIGHTS
    worth = 10 * (wU * min(1.0, useful / _FULL_USEFUL_WORDS) + wVol * volume + wJ * japShare + wW * wordEase)
    worth = max(0.0, worth - _REPEAT_PENALTY * stats["repeatShare"])
    return {"ease": ease, "worth": worth, "wordEase": wordEase, "repetition": repetition, "useful": useful,
            "notJapanese": notJapanese, "verdict": _verdictFor(worth, notJapanese, hasKorean(stats))}


def hasKorean(stats: dict) -> bool:
    """Whether the song has any Korean at all (so messages only mention Korean when it is really there)."""
    return stats.get("koreanSyllables", 0) > 0 or stats.get("koreanShare", 0.0) > 0


def _verdictFor(worth: float, notJapanese: bool = False, withKorean: bool = False) -> str:
    if notJapanese:
        languages = "English / Korean" if withKorean else "English"
        return f"NOT REALLY A JAPANESE SONG - skip (mostly {languages} with a little Japanese sprinkled in)"
    for threshold, text in _VERDICTS:
        if worth >= threshold:
            return text
    return _VERDICTS[-1][1]


def notes(stats: dict, words: dict) -> list:
    """Plain-language warnings that the two scores can hide."""
    out = []
    if stats["englishShare"] >= _LOTS_OF_ENGLISH_SHARE:
        out.append(f"A lot of English ({stats['englishShare']:.0%} of the sung length): less Japanese to learn or label.")
    if stats.get("koreanShare", 0.0) >= _SOME_KOREAN_SHARE:
        out.append(f"Korean is {stats['koreanShare']:.0%} of the sung length (not graded): a mixed-language song.")
    if words["unique"] < 30:
        out.append(f"Only {words['unique']} unique Japanese words: thin material.")
    if stats["freshJpLines"] < 15:
        out.append(f"Only {stats['freshJpLines']} new Japanese lines: little line-distribution work.")
    if stats["repeatShare"] >= _CHORUS_REPEAT_NOTE:
        out.append(f"{stats['repeatShare']:.0%} of the Japanese lines are repeats (the most repeated line comes up "
                   f"{stats['mostRepeatedCount']}x): the same chorus again is padding, not new material.")
    counts = words["counts"]
    if words["unique"] and counts["hard"] / words["unique"] >= 0.15:
        out.append("15%+ of the words are hard (N1 or uncommon): poetic / hard going for an N3 goal.")
    if words["unique"] and counts["rare"] / words["unique"] >= 0.15:
        out.append("15%+ of the words are rare (in no frequency list): literary words or unusual spellings.")
    if stats["katakanaWords"] >= 5:
        out.append(f"{stats['katakanaWords']} katakana words (not graded): good katakana-reading practice.")
    return out


def buildReport(text: str) -> str:
    from core.kanji_reference import analyzeSelection
    lines = cleanLyrics(text)
    joined = "\n".join(lines)
    stats = textStats(lines, japaneseMorae(joined))
    if not stats["jpChars"]:
        return "No Japanese found in that text - copy the Japanese lyrics and try again."
    entries = analyzeSelection("\n".join(lines), 0, len("\n".join(lines)))
    words = wordStats(entries)
    score = scoreSong(stats, words)
    c = words["counts"]

    out = []
    out.append("=" * 60)
    out.append(f"  EASE  {score['ease']:4.1f} / 10 (of the Japanese that is there)      WORTH  {score['worth']:4.1f} / 10")
    out.append(f"  Verdict: {score['verdict']}")
    out.append("=" * 60)
    out.append(f"Lines: {stats['lines']} ({stats['jpLines']} with Japanese = {stats['jpLineShare']:.0%}, "
               f"{stats['noJapaneseLines']} with no Japanese)")
    out.append(f"New material: {stats['freshJpLines']} of {stats['jpLines']} Japanese lines are new "
               f"({stats['exactRepeats']} word-for-word repeats, {stats['nearRepeats']} lightly changed repeats); "
               f"most repeated: x{stats['mostRepeatedCount']}")
    japanese = 1 - nonJapaneseShare(stats)
    sung = (f"Sung length: Japanese {japanese:.0%} ({stats['japaneseMorae']} beats) | "
            f"English {stats['englishShare']:.0%} ({stats['englishSyllables']} syllables)")
    if hasKorean(stats):
        sung += f" | Korean {stats['koreanShare']:.0%} ({stats['koreanSyllables']} syllables)"
    out.append(sung)
    out.append(f"Unique words: {words['unique']} ({words['tokens']} total, word repetition {score['repetition']:.0%} - "
               f"that helps EASE; only repeated LINES lower WORTH)")
    out.append(f"  already known: {c['known']} | learning: {c['learning']} (from your flashcards, {words.get('knownKanji', 0)} known kanji)")
    out.append(f"  easy: {c['easy']} | Chinese cognate: {c['cognate']} | mid: {c['mid']} | hard: {c['hard']} | rare: {c['rare']}")
    out.append(f"Average word ease: {score['wordEase']:.2f} (1.0 = all cheap) | useful-word score (new cheap words + half credit for known): {score['useful']:.0f}")
    for line in notes(stats, words):
        out.append(f"! {line}")
    hardest = [(lemma, lv, e["lemmaReading"]) for lemma, (kind, lv, e) in words["buckets"].items()
               if kind in ("hard", "rare")]
    if hardest:
        out.append("")
        out.append("Hard / rare words: " + "  ".join(f"{l}({r})" for l, lv, r in hardest[:25]))
    return "\n".join(out)


def _readClipboard():
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        try:
            return root.clipboard_get()
        finally:
            root.destroy()
    except Exception:
        return ""


def _readPasted() -> str:
    print("Paste the lyrics, then type END on its own line and press Enter:")
    lines = []
    for line in sys.stdin:
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if argv:
        with open(argv[0], "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print("Copy the lyrics first, then press Enter to grade the clipboard (or type P + Enter to paste them here).")
        choice = input("> ").strip().lower()
        text = _readPasted() if choice == "p" else _readClipboard()
        if not _JP_CHAR.search(text or ""):
            print("(Nothing Japanese on the clipboard.)")
            text = _readPasted()
    print()
    print(buildReport(text))


if __name__ == "__main__":
    main()
