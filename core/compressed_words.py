"""
Words whose い is sung squeezed into the syllable before it (ない -> "nai", たい, 愛 -> "ai", 曖昧 -> "ai-mai"), kept in
`data/compressed_words.txt`: one word per line (kanji or hiragana, exactly as it is written in the lyric), `#` starts a
comment. A lyric word is squeezed when it CONTAINS a listed word, so ない also covers 知らない and ないで, and 愛 covers
愛の and 愛してる. The entry is matched against the written text, not the reading, so add both spellings (愛 and あい)
if you use both.

For a squeezed word, karaoke_timing marks every い that follows another sung beat as `held` (see squeezableBeats): the
tap dialog steps over it like the い of せい, instead of asking for a tap on a syllable nobody sings. The tap dialog has
a button for this on every word that has such an い.

Add a word: the button in the tap dialog, or edit the file, or
`venv/Scripts/python.exe -m core.compressed_words add 愛 ないで` (also `remove`, `list`).
"""

import os
import sys

_PATH = os.path.join("data", "compressed_words.txt")
_NOT_A_SYLLABLE = set("っんー")              # a beat that is not a sung syllable cannot swallow an い
_cache = {"mtime": None, "path": None, "words": ()}


def _read(path: str) -> tuple:
    if not os.path.exists(path):
        return ()
    with open(path, "r", encoding="utf-8") as f:
        lines = (line.split("#", 1)[0].strip() for line in f)
        return tuple(dict.fromkeys(line for line in lines if line))


def loadWords(path: str = None) -> tuple:
    """The listed words, re-read whenever the file changes (so an edit applies without restarting the app)."""
    path = path or _PATH
    mtime = os.stat(path).st_mtime_ns if os.path.exists(path) else None
    if _cache["path"] != path or _cache["mtime"] != mtime:
        _cache.update(path=path, mtime=mtime, words=_read(path))
    return _cache["words"]


def isCompressed(text: str, path: str = None) -> bool:
    """Does the lyric word `text` contain a listed word?"""
    return any(word in text for word in loadWords(path))


def squeezableBeats(beats: list) -> list:
    """Indices of the beats (hiragana) that can be squeezed into the one before: an い after a sung syllable, except
    where tapping already folds it (the い of せい, see karaoke_timing.isHeldVowel)."""
    from core.karaoke_timing import isHeldVowel
    return [i for i in range(1, len(beats))
            if beats[i] == "い" and beats[i - 1][-1:] not in _NOT_A_SYLLABLE and not isHeldVowel(beats[i - 1], beats[i])]


def addWord(word: str, path: str = None) -> bool:
    """Append `word`; False if it was already listed."""
    path, word = path or _PATH, word.strip()
    if not word or "#" in word or any(ch.isspace() for ch in word):
        raise ValueError(f"Not a usable word: {word!r}")
    if word in _read(path):
        return False
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    needsBreak = os.path.exists(path) and os.path.getsize(path) > 0
    if needsBreak:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needsBreak = f.read(1) != b"\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if needsBreak else "") + word + "\n")
    _cache["path"] = None                        # a same-tick edit must not be served from the cache
    return True


def removeWord(word: str, path: str = None) -> bool:
    path = path or _PATH
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    kept = [line for line in lines if line.split("#", 1)[0].strip() != word.strip()]
    if len(kept) == len(lines):
        return False
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(kept) + ("\n" if kept else ""))
    _cache["path"] = None
    return True


def removeMatching(text: str, path: str = None) -> list:
    """Remove every listed word that `text` contains (what makes `text` squeezed); returns the words removed."""
    gone = [word for word in loadWords(path) if word in text]
    for word in gone:
        removeWord(word, path)
    return gone


def _main(argv: list) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows consoles default to cp1252
    command, words = (argv[0] if argv else "list"), argv[1:]
    if command == "add" and words:
        for word in words:
            print(f"{'added' if addWord(word) else 'already listed'}: {word}")
    elif command == "remove" and words:
        for word in words:
            print(f"{'removed' if removeWord(word) else 'not listed'}: {word}")
    elif command == "list":
        print("\n".join(loadWords()))
    else:
        print("usage: python -m core.compressed_words [list | add WORD... | remove WORD...]")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
