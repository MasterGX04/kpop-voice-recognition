"""Picks which occurrence of a word a flashcard shows/plays, for variety when a line repeats."""
import random

# Same count the cloze drill scans (gui/vocab_review_api._CLOZE_OCCURRENCE_LIMIT) - enough to cover a song's repeats.
SCAN_LIMIT = 20


def _sameLine(a, b) -> bool:
    return (a.get("lyricLine") or "").strip() == (b.get("lyricLine") or "").strip()


def pickVariant(occurrences: list, rng=random):
    """`occurrences` is one word's occurrences in lyric order (all one song, or all from any song). The card's line is
    the first one, as before; but when that exact lyric text is sung again in the same song - the chorus "For You" gives
    to Jungkook, then V, then Jin - one of those takes is chosen at random, so the audio (singer, timing, colour) varies
    between visits. Returns None for an empty list."""
    if not occurrences:
        return None
    first = occurrences[0]
    takes = [o for o in occurrences
             if o.get("group") == first.get("group") and o.get("song") == first.get("song") and _sameLine(o, first)]
    return rng.choice(takes)
