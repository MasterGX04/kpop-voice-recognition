"""Grouping for the "Duplicate Existing Lyrics" picker: lyrics sorted by singer, each shown as a short
text preview instead of "['Yuna'] -> 2364". Songs repeat their chorus, so lines with identical text
(same singer, same language) collapse into one entry with a repeat count; duplicating only copies text,
so the first occurrence stands in for all of them."""
from core.lyric_text import stripAll

PREVIEW_CHARS = 26


def lyricPreview(lyric, maxChars: int = PREVIEW_CHARS) -> str:
    """First non-empty line of the lyric (the written/Korean/Japanese text, else the English), clipped."""
    for raw in (getattr(lyric, "koreanLyric", ""), getattr(lyric, "englishTrans", "")):
        text = " / ".join(l.strip() for l in stripAll(raw or "").splitlines() if l.strip())
        if text:
            return text if len(text) <= maxChars else text[:maxChars - 1] + "…"
    return "(empty)"


def groupLyricsForPicker(lyrics: dict, memberOrder=()):
    """-> [(singerLabel, [(entryLabel, lyricId), ...]), ...]. Singers follow `memberOrder` (then any other
    names alphabetically, duets by their joined names); entries within a singer run in song order."""
    groups = {}
    for lid, lyric in lyrics.items():
        names = getattr(lyric, "memberNames", [])
        names = [names] if isinstance(names, str) else list(names)
        groups.setdefault(" + ".join(names) or "(no singer)", []).append((lid, lyric, names))

    def singerKey(label):
        names = groups[label][0][2]
        first = names[0] if names else ""
        rank = list(memberOrder).index(first) if first in memberOrder else len(memberOrder)
        return (rank, len(names), label)

    result = []
    for label in sorted(groups, key=singerKey):
        merged = {}   # (language, adlib, previewText) -> [lyricId, count]
        for lid, lyric, _ in sorted(groups[label], key=lambda g: getattr(g[1], "startChunk", 0) or 0):
            key = (getattr(lyric, "language", ""), bool(getattr(lyric, "isAdLib", False)), lyricPreview(lyric, 10 ** 6))
            if key in merged:
                merged[key][1] += 1
            else:
                merged[key] = [lid, 1, lyric]
        entries = []
        for (language, isAdLib, _), (lid, count, lyric) in merged.items():
            tags = ("EN " if language == "English" else "") + ("ad-lib " if isAdLib else "")
            tags = f"[{tags.strip()}] " if tags else ""
            repeat = f"  ×{count}" if count > 1 else ""
            entries.append((f"{tags}{lyricPreview(lyric)}{repeat}", lid))
        result.append((label, entries))
    return result
