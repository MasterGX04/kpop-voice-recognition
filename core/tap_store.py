"""
Saved tap-along takes: one file per song, `saved_labels/<group>/taps/<song>_taps.json`, keyed by lyricId. See
.claude/KARAOKE_PLAN.md Part 5.

A take is the chunk each word was tapped at (lag already removed), plus a hash of the word list it was tapped
against. It lives in its own file - not `_lyrics.json` - because the Tk Lyric Editor rebuilds every lyric entry from
its LyricBox and would silently drop unknown keys, and in a `taps/` subfolder to keep the song folders uncluttered.

When the lyric still segments into the same words (`wordsHash`) the take applies as saved. When the words changed
(wording edited, pause marker added, kanji split) the take also keeps the word texts it was tapped against
(`wordTexts`), so `getTake` diffs old against new and carries every tap of an unchanged word over to its new index; the
changed words just lose their tap and are interpolated like any untapped word (`remapped` / `dropped` say how many).
It is "stale" - nothing applied - only when no word survives or the take predates `wordTexts`. Absolute chunks, so
moving the card's own startChunk is harmless.

Format: {lyricId: {"hash": str, "wordTexts": [str]|absent, "lag": float|null, "words": {"<wordIndex>": chunk}, "raw": {"<wordIndex>": chunk}|absent,
"rate": float|absent, "takenAt": iso8601}}. `words` is what is applied (lag removed, any fine-tune nudges included);
`raw` is the taps exactly as the page clock read them, with the playback `rate`, so a take can be re-derived when the
lag logic improves. Takes saved before `raw` existed simply have none.
Written via temp file + replace so a crash cannot leave a half-written file; an unreadable file is refused, never
overwritten.
"""

import difflib
import hashlib
import json
import os
from datetime import datetime, timezone


class TapStoreError(ValueError):
    """A problem the user should read (unreadable file...), not a bug."""


def tapsPath(group: str, song: str, root: str = ".") -> str:
    return os.path.join(root, "saved_labels", group, "taps", f"{song}_taps.json")


def wordsHash(words: list) -> str:
    """Fingerprint of the words one tap is taken for (`timeLine(...)["words"]`), order included."""
    return hashlib.sha1("\x1f".join(words).encode("utf-8")).hexdigest()[:16]


def _load(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TapStoreError(f"Could not read {path}: {exc}")
    if not isinstance(data, dict):
        raise TapStoreError(f"Unexpected format in {path}")
    return data


def _remapIndices(oldWords: list, newWords: list) -> dict:
    """{old word index: new word index} for the words that survive an edit, in order (difflib's matching blocks)."""
    matcher = difflib.SequenceMatcher(None, oldWords, newWords, autojunk=False)
    return {block.a + k: block.b + k for block in matcher.get_matching_blocks() for k in range(block.size)}


def getTake(group: str, song: str, lyricId: str, words: list, root: str = ".") -> dict:
    """{"status": "none" | "stale" | "ok", "anchors": {wordIndex: chunk}, "lag": float|None, "takenAt": str|None,
    "raw": {wordIndex: chunk}|None, "rate": float|None}. `anchors` and `raw` are empty/None unless status is "ok"."""
    entry = _load(tapsPath(group, song, root)).get(lyricId) if lyricId else None
    if not entry:
        return {"status": "none", "anchors": {}, "lag": None, "takenAt": None, "raw": None, "rate": None}
    remap = None
    if entry.get("hash") != wordsHash(words):
        oldWords = entry.get("wordTexts")
        remap = _remapIndices(oldWords, words) if oldWords else {}
        if not any(str(i) in (entry.get("words") or {}) for i in remap):
            remap = None
    if entry.get("hash") != wordsHash(words) and remap is None:
        return {"status": "stale", "anchors": {}, "lag": entry.get("lag"), "takenAt": entry.get("takenAt"),
                "raw": None, "rate": None}
    def place(table):
        if remap is None:
            return {int(i): chunk for i, chunk in table.items() if 0 <= int(i) < len(words)}
        return {remap[int(i)]: chunk for i, chunk in table.items() if int(i) in remap}

    stored = entry.get("words") or {}
    anchors = place(stored)
    raw = entry.get("raw")
    return {"status": "ok", "anchors": anchors, "lag": entry.get("lag"), "takenAt": entry.get("takenAt"),
            "raw": place(raw) if raw else None, "rate": entry.get("rate"),
            "remapped": remap is not None, "dropped": len(stored) - len(anchors)}


def saveTake(group: str, song: str, lyricId: str, words: list, anchors: dict, lag=None, root: str = ".",
             raw: dict = None, rate: float = None) -> None:
    """Replace the lyric's take (an empty `anchors` clears it). Other lyrics' takes in the file are untouched.
    `raw` / `rate`: the uncorrected taps and playback speed, kept beside the applied `anchors`."""
    if not lyricId:
        raise TapStoreError("This lyric has no id, so a take cannot be saved for it.")
    path = tapsPath(group, song, root)
    data = _load(path)
    if anchors:
        data[lyricId] = {
            "hash": wordsHash(words),
            "wordTexts": list(words),
            "lag": lag,
            "words": {str(i): round(float(chunk), 1) for i, chunk in sorted(anchors.items())},
            "takenAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if raw:
            data[lyricId]["raw"] = {str(i): round(float(chunk), 2) for i, chunk in sorted(raw.items())}
        if rate is not None:
            data[lyricId]["rate"] = float(rate)
    else:
        data.pop(lyricId, None)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
