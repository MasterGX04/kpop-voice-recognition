"""
File/take lookup around core.karaoke_timing: pick the lyric text to time and apply a saved tap-along take.
Shared by the flashcard API (gui/vocab_review_api.py) and the Tk LyricBox so the two surfaces cannot drift apart.
Timing math (weights, rows, take merging) stays in core.karaoke_timing; none of it is re-implemented here.
"""

from core import tap_store
from core.karaoke_timing import timeLine
from core.lyric_text import HYPHEN_SPLIT_MARK, dropColourBars, findRawLyricEntry, stripAll


def rawLyric(entry):
    """The sung text of a lyrics-file entry, markers kept. Japanese/Korean cards keep it in `korean` (`english` is the
    translation); an English card keeps its lyric in `english` and leaves `korean` empty."""
    if entry.get("language") in ("Japanese", "Korean"):
        return entry.get("korean") or ""
    return entry.get("english") or entry.get("korean") or ""


def timingTextOf(entry):
    """What timeLine is given for a lyrics-file entry: the raw lyric (single "|" dropped, "||" voice splits kept) with the entry's per-lyric
    `splitHyphens` flag carried as a leading HYPHEN_SPLIT_MARK, so every timing caller honours it with no extra argument."""
    text = dropColourBars(rawLyric(entry))
    return HYPHEN_SPLIT_MARK + text if entry.get("splitHyphens") else text


def timingText(group, song, lyricLine, lyricId):
    """(text for timeLine, lyricId): the raw lyric (pause markers and split-kanji readings kept, single "|" dropped, "||" voice splits kept)
    recovered from the song's lyrics file by `lyricId`, else by matching the clean line; the clean line itself
    when no match. The resolved id is what taps are stored under, so a card without one still finds its take."""
    from core.vocab_sync import _readLyricEntries, _lyricsPath

    text = stripAll(lyricLine)
    entry = findRawLyricEntry(_readLyricEntries(_lyricsPath(group, song)), lyricId, text)
    if entry is None:
        return text, lyricId
    return timingTextOf(entry), entry.get("lyricId") or lyricId


def tapKey(lyricId, unit):
    """Takes are kept per unit: word takes under the lyric id itself (as first saved), syllable takes beside it."""
    return lyricId if unit == "word" else f"{lyricId}#{unit}"


def peerSpans(group, song, rows, entries=None):
    """[{"lyricId", "text", "start"}] for every lyric of the song that has a span: the raw lyric text (as timingText
    gives it) and the chunk its span starts at. Lets a lyric borrow the take of an identical line sung elsewhere."""
    from core.label_runs import resolveAllSpans
    from core.vocab_sync import _readLyricEntries, _lyricsPath

    entries = _readLyricEntries(_lyricsPath(group, song)) if entries is None else entries
    entries = entries or []
    spans = resolveAllSpans(rows, entries)
    peers = []
    for index, entry in enumerate(entries):
        span = spans.get(index)
        if entry.get("lyricId") and span and span[0] is not None:
            peers.append({"lyricId": entry["lyricId"], "text": timingTextOf(entry),
                          "start": span[0]})
    return peers


def _plain(text):
    """Case, punctuation and spacing folded away: what 'the same line' means when borrowing a take."""
    return "".join(ch for ch in stripAll(text).casefold() if ch.isalnum())


def _borrowTake(group, song, text, lyricId, unit, words, startChunk, peers, language, rows, singers):
    """The take of another lyric with the same text (a different member singing the same line; case, punctuation
    and spacing do not matter), shifted so it starts where this lyric's span does. The peer's words are re-derived
    and its take read against them, so it applies exactly as saved; it is only borrowed when its words match ours
    one for one once case and punctuation are ignored (so index N is the same word in both).
    (peer, take with anchors/raw shifted) or None."""
    wanted = _plain(text)
    plainWords = [_plain(w) for w in words]
    for peer in peers:
        if peer["lyricId"] == lyricId or _plain(peer["text"]) != wanted:
            continue
        peerWords = timeLine(peer["text"], language, startChunk, startChunk + 1, rows, singers, unit=unit)["words"]
        if [_plain(w) for w in peerWords] != plainWords:
            continue
        take = tap_store.getTake(group, song, tapKey(peer["lyricId"], unit), peerWords)
        if take["status"] != "ok" or not take["anchors"] or take["remapped"]:
            continue
        delta = startChunk - peer["start"]
        shifted = dict(take, anchors={i: c + delta for i, c in take["anchors"].items()})
        if take["raw"]:
            shifted["raw"] = {i: c + delta for i, c in take["raw"].items()}
        return peer, shifted
    return None


def timed(group, song, startChunk, endChunk, text, lyricId, rows, singers, language, unit, peers=None):
    """The card's timing with its saved take applied. `unit` None = automatic: a syllable take if one applies,
    else a word take, else the plain estimate (word units). Adds tapStatus ("none" | "ok" | "stale"), tapRemapped /
    tapDropped (the words changed since the take: it was carried over by diff, losing that many taps), tapLag,
    tapUnit (which take is applied) and the resolved lyricId.

    A lyric with no take of its own borrows that of another lyric with the identical text (same line, different
    member), shifted to its own span: tap one, the repeats follow. `tapBorrowedFrom` names the source lyric. `peers`
    (peerSpans) may be passed to avoid recomputing it per lyric."""
    def run(u, anchors=None):
        return timeLine(text, language, startChunk, endChunk, rows, singers, anchors=anchors, unit=u)

    units = [unit] if unit else ["syllable", "word"]
    stale = False
    results = {}
    for u in units:
        results[u] = run(u)
        take = tap_store.getTake(group, song, tapKey(lyricId, u), results[u]["words"])
        if take["status"] == "ok" and take["anchors"]:
            result = run(u, take["anchors"])
            result.update(tapStatus="ok", tapLag=take["lag"], tapUnit=u, lyricId=lyricId, anchors=take["anchors"],
                          raw=take["raw"], tapRate=take["rate"], tapRemapped=take["remapped"], tapDropped=take["dropped"])
            return result
        stale = stale or take["status"] == "stale"

    if peers is None:
        peers = peerSpans(group, song, rows)
    for u in units:
        found = _borrowTake(group, song, text, lyricId, u, results[u]["words"], startChunk, peers,
                            language, rows, singers)
        if found:
            peer, take = found
            result = run(u, take["anchors"])
            result.update(tapStatus="ok", tapLag=take["lag"], tapUnit=u, lyricId=lyricId, anchors=take["anchors"],
                          raw=take["raw"], tapRate=take["rate"], tapRemapped=False, tapDropped=take["dropped"],
                          tapBorrowedFrom=peer["lyricId"])
            return result

    shown = results[unit or "word"]
    shown.update(tapStatus="stale" if stale else "none", tapLag=None, tapUnit=None, lyricId=lyricId)
    return shown


def timedLyric(group, song, entry, labels, span, singers=None, language="Japanese", unit=None, peers=None):
    """One lyric entry (as LyricsEditor._entryFromLyricBox builds it) timed over its resolved `span` (start, end) from
    core.label_runs.resolveAllSpans, with any saved take applied. None when there is no usable span."""
    if not span:
        return None
    startChunk, endChunk = span
    if startChunk is None or endChunk is None or endChunk <= startChunk:
        return None
    if singers is None:
        names = entry.get("memberName")
        singers = names if isinstance(names, list) else ([names] if names else [])
    text, lyricId = timingText(group, song, rawLyric(entry), entry.get("lyricId"))
    return timed(group, song, startChunk, endChunk, text, lyricId, labels, singers, language, unit, peers)


def timeSong(group, song, lyricEntries, labels=None):
    """{lyricId: {"span": (start, end), "timing": timedLyric(...)}} for every karaoke-capable lyric of a song. Resolves
    all spans once (core.label_runs.resolveAllSpans) and times each lyric with its saved take. `labels` default to the
    song's saved label file (unsaved in-memory edits are not seen: recompute on song load, see TK_KARAOKE_PLAN.md).
    Ad-libs and lyrics without a span are left out; every language is timed (non-Japanese text is split on spaces)."""
    from core.label_runs import resolveAllSpans
    from core.song_stats import loadRawLabels

    labels = loadRawLabels(group, song) if labels is None else labels
    spans = resolveAllSpans(labels, lyricEntries)
    peers = peerSpans(group, song, labels, lyricEntries)
    out = {}
    for index, entry in enumerate(lyricEntries):
        lyricId = entry.get("lyricId")
        if not lyricId or entry.get("isAdLib"):
            continue
        span = spans.get(index)
        timing = timedLyric(group, song, entry, labels, span, language=entry.get("language") or "English", peers=peers)
        if timing is not None:
            out[lyricId] = {"span": tuple(span), "timing": timing}
    return out


def wordStarts(timing):
    """[(startChunk, text)] of the timed words, in line order (the pieces that are words)."""
    return [(p["startChunk"], p["text"]) for p in timing["pieces"] if p.get("isWord")]


def litWords(timing, chunk):
    """Indexes (into wordStarts) of the words already started at `chunk`. A pure function of the chunk, so a seek
    or a video-export frame needs no history."""
    return [i for i, (start, _) in enumerate(wordStarts(timing)) if start <= chunk]


_KANA_FOLD = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})


_LONG_VOWEL_KANA = set("ぁぃぅぇぉあいうえおー")
_PARTICLE_READINGS = {("は", "わ"), ("へ", "え"), ("を", "お")}   # written one way, sung another


def _isKana(ch):
    return 0x3041 <= ord(ch) <= 0x30FF


def _isKanji(ch):
    return 0x4E00 <= ord(ch) <= 0x9FFF or ch == "々"


def _runs(text):
    """[(isKanji, characters)] runs of a word, or None when it holds anything but kana and kanji (Latin, digits...)."""
    runs = []
    for ch in text:
        if _isKanji(ch):
            kind = True
        elif _isKana(ch):
            kind = False
        else:
            return None
        if runs and runs[-1][0] == kind:
            runs[-1][1] += ch
        else:
            runs.append([kind, ch])
    return [(kind, chars) for kind, chars in runs]


def _matchKana(run, syllables, i):
    """Index after the syllables from `i` that spell the kana `run` one character for one (katakana folded; a label ー
    is the long-vowel kana; は/へ/を may be sung わ/え/お), else None."""
    pos = 0
    while pos < len(run):
        if i >= len(syllables):
            return None
        label = syllables[i].get("label") or ""
        chars = run[pos:pos + len(label)]
        if not label or len(chars) != len(label):
            return None
        folded = chars.translate(_KANA_FOLD)
        if label == "ー":
            ok = folded in _LONG_VOWEL_KANA
        else:
            ok = folded == label.translate(_KANA_FOLD) or (folded, label.translate(_KANA_FOLD)) in _PARTICLE_READINGS
        if not ok:
            return None
        pos += len(label)
        i += 1
    return i if pos == len(run) else None


def _align(runs, k, i, syllables):
    """[(characters, firstSyllableIndex, endSyllableIndex)] splitting runs[k:] over syllables[i:], or None. A kana run takes the
    syllables that spell it; a kanji run takes however many it needs to reach the next kana run (at least one)."""
    if k == len(runs):
        return [] if i == len(syllables) else None
    isKanji, chars = runs[k]
    if isKanji:
        for j in range(i + 1, len(syllables) + 1):
            rest = _align(runs, k + 1, j, syllables)
            if rest is not None:
                return [(chars, i, j)] + rest
        return None
    j = _matchKana(chars, syllables, i)
    if j is None:
        return None
    rest = _align(runs, k + 1, j, syllables)
    if rest is None:
        return None
    pieces, pos = [], 0
    for n in range(i, j):
        size = len(syllables[n].get("label") or "")
        pieces.append((chars[pos:pos + size], n, n + 1))
        pos += size
    return pieces + rest


def _isHangul(ch):
    return 0xAC00 <= ord(ch) <= 0xD7A3


def _hangulChars(text, syllables):
    """A Hangul word is one block per syllable and syllable takes tap one unit per block, so each block lights at its own
    tapped time (never an even step across the word). Trailing punctuation stays with the last block. None when the
    word is not purely Hangul or its blocks do not match the syllable units one for one."""
    letters = [ch for ch in text if ch.isalnum()]
    if not syllables or not letters or not all(_isHangul(ch) for ch in letters) or len(letters) != len(syllables):
        return None
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        elif out:
            out[-1] += ch
        else:
            return None
    return [(chars, syl["startChunk"], syl.get("endChunk")) for chars, syl in zip(out, syllables)]


def _syllableChars(piece):
    """[(characters, startChunk, endChunk)] splitting a Japanese word into what is sung when: each kana syllable on its own and
    each kanji run (浮, 上, 鮮: the kanji between kana) as one unit starting at its first syllable, so 浮かび上がる
    is 浮 か び 上 が る, not one block. Needs the word's syllable times to account for its characters (see _align);
    anything that does not line up, or holds Latin/digits, lights whole (None)."""
    syllables = piece.get("syllables")
    text = piece.get("text") or ""
    hangul = _hangulChars(text, syllables)
    if hangul is not None:
        return hangul
    runs = _runs(text)
    if not syllables or runs is None:
        return None
    aligned = _align(runs, 0, 0, syllables)
    if not aligned or len(aligned) < 2:
        return None
    return [(chars, syllables[n]["startChunk"], syllables[m - 1].get("endChunk")) for chars, n, m in aligned]


STEP_MIN_CHUNKS = 8   # a multi-character unit sung at least this long (320 ms) is lit character by character


def _stepped(chars, start, end):
    """[(characters, startChunk)] for one unit. A canvas cannot wipe text, so a long unit of several characters (an
    English word, a kanji compound, a Hangul word) steps through its characters instead: character k starts k/n of
    the way through [start, end). Trailing punctuation stays with the last letter; short units stay whole."""
    if end is None or len(chars) < 2 or end - start < STEP_MIN_CHUNKS:
        return [(chars, start)]
    steps = []
    for ch in chars:
        if steps and not ch.isalnum():
            steps[-1] += ch
        else:
            steps.append(ch)
    if len(steps) < 2:
        return [(chars, start)]
    return [(step, start + (end - start) * k / len(steps)) for k, step in enumerate(steps)]


def karaokeUnits(timing):
    """([(plainStart, plainEnd, unitIndex or None)], [startChunk per unit]) over the sung text with markers stripped:
    what the Tk lyric box lights, one unit at a time. A Japanese word lights per kana syllable and per kanji run (see
    _syllableChars); every other word (Latin, Hangul, a word whose syllables do not add up) is one unit at its start;
    gaps and punctuation have unitIndex None (always lit). A unit of several characters that is held long enough
    steps through them (see _stepped). Needs a syllable-unit timing for syllables; a word-unit timing simply gives
    whole words."""
    segments, starts, pos = [], [], 0
    for piece in timing["pieces"]:
        text = piece.get("text") or ""
        if not text:
            continue
        if not piece.get("isWord"):
            segments.append((pos, pos + len(text), None))
            pos += len(text)
            continue
        units = _syllableChars(piece) or [(text, piece["startChunk"], piece.get("endChunk"))]
        for chars, start, end in units:
            for step, chunk in _stepped(chars, start, end):
                segments.append((pos, pos + len(step), len(starts)))
                starts.append(chunk)
                pos += len(step)
    return segments, starts


def litUnits(timing, chunk):
    """Indexes (into karaokeUnits' starts) of the units already started at `chunk`."""
    return [i for i, start in enumerate(karaokeUnits(timing)[1]) if start <= chunk]
