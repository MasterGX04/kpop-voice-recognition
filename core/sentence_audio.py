"""
Spoken audio for example sentences (the Tatoeba / own / pasted-text lines, which have no song clip), made with edge-tts neural voices.

  - ONE clip per sentence, kept on disk forever: data/sentence_audio/<voice>/<speed>/<sha1 of the text>.mp3 (git-ignored like all mp3).
    After the first time a sentence is spoken (or pre-generated) it plays offline.
  - The voice is RANDOM per sentence but stable: Nanami or Keita is picked from the sentence's hash, so a sentence always sounds the same
    and a card never switches speakers between reviews. Across sentences the two voices come out about 50/50.
  - Speeds: "normal" and "slow" (-30%). Slow is its own cached file.
  - edge-tts is an UNOFFICIAL route into Microsoft's online read-aloud service (no key, no quota, but it can change without notice). When a
    clip cannot be made (offline, or the service rejects the request, e.g. 403) ensureAudio raises SpeechUnavailable with a plain message;
    if it keeps failing with 403, upgrade it: venv/Scripts/python.exe -m pip install --upgrade edge-tts

    venv/Scripts/python.exe -X utf8 -m core.sentence_audio                 # how many sentences have / lack audio
    venv/Scripts/python.exe -X utf8 -m core.sentence_audio --apply [--limit 100] [--slow]   # pre-generate the missing ones
"""

import asyncio
import hashlib
import os
import re
import sys
import tempfile

VOICES = ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural")
SPEEDS = {"normal": "+0%", "slow": "-30%"}
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "sentence_audio")
CONCURRENCY = 3


class SpeechUnavailable(RuntimeError):
    """The clip could not be made (no internet, or the online service refused)."""


def speakable(text: str) -> str:
    """The text as spoken: lyric markers ("||" parallel voices) and line breaks become plain spaces."""
    return re.sub(r"\s+", " ", (text or "").replace("||", " ")).strip()


def voiceFor(text: str) -> str:
    """Nanami or Keita, chosen from the sentence's hash (random-looking, but the same every time for the same sentence)."""
    digest = hashlib.sha1(speakable(text).encode("utf-8")).digest()
    return VOICES[digest[0] % len(VOICES)]


def pathFor(text: str, speed: str = "normal") -> str:
    key = hashlib.sha1(speakable(text).encode("utf-8")).hexdigest()[:20]
    return os.path.abspath(os.path.join(CACHE_DIR, voiceFor(text).split("-")[2].replace("Neural", ""), speed, key + ".mp3"))


def isCached(text: str, speed: str = "normal") -> bool:
    return os.path.exists(pathFor(text, speed))


async def _synth(text: str, voice: str, rate: str, path: str):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate).save(path)


def _synthToCache(text: str, speed: str) -> str:
    path = pathFor(text, speed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".mp3", dir=os.path.dirname(path))
    os.close(fd)
    try:
        asyncio.run(_synth(speakable(text), voiceFor(text), SPEEDS[speed], tmp))
        if os.path.getsize(tmp) == 0:
            raise SpeechUnavailable("The speech service returned no audio.")
        os.replace(tmp, path)             # a clip appears whole or not at all
    except SpeechUnavailable:
        raise
    except Exception as exc:
        raise SpeechUnavailable(f"Could not make the audio ({type(exc).__name__}: {exc}). Check the internet connection; "
                                f"if it keeps failing, upgrade edge-tts.") from exc
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def ensureAudio(text: str, speed: str = "normal") -> str:
    """Path of the sentence's mp3, making it first if it is not on disk yet. Raises SpeechUnavailable when it cannot be made."""
    if speed not in SPEEDS:
        raise ValueError(f"speed must be one of {tuple(SPEEDS)}")
    if not speakable(text):
        raise ValueError("Nothing to speak.")
    path = pathFor(text, speed)
    return path if os.path.exists(path) else _synthToCache(text, speed)


def sentencesInDb(conn) -> list:
    """Distinct lines that have no song clip (start_chunk NULL): example sentences and pasted text."""
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT lyric_line FROM vocab_occurrence_ja WHERE start_chunk IS NULL AND lyric_line IS NOT NULL ORDER BY lyric_line")]


def pregenerate(texts, speed: str = "normal", limit=None) -> dict:
    """Make the missing clips among `texts`, a few at a time. Stops early after 5 failures in a row (offline / refused). Returns
    {"total", "already", "made", "failed", "stoppedEarly"}."""
    texts = [t for t in dict.fromkeys(texts) if speakable(t)]
    todo = [t for t in texts if not isCached(t, speed)]
    if limit is not None:
        todo = todo[:limit]
    result = {"total": len(texts), "already": len(texts) - len([t for t in texts if not isCached(t, speed)]),
              "made": 0, "failed": 0, "stoppedEarly": False}

    async def run():
        sem = asyncio.Semaphore(CONCURRENCY)
        streak = 0

        async def one(text):
            nonlocal streak
            if result["stoppedEarly"]:
                return
            async with sem:
                path = pathFor(text, speed)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = path + ".part"
                try:
                    await _synth(speakable(text), voiceFor(text), SPEEDS[speed], tmp)
                    os.replace(tmp, path)
                    result["made"] += 1
                    streak = 0
                except Exception:
                    result["failed"] += 1
                    streak += 1
                    if streak >= 5:
                        result["stoppedEarly"] = True
                finally:
                    if os.path.exists(tmp):
                        os.remove(tmp)
        await asyncio.gather(*(one(t) for t in todo))
    asyncio.run(run())
    return result


if __name__ == "__main__":
    from core.vocab_db import getConnection
    args = sys.argv[1:]
    speed = "slow" if "--slow" in args else "normal"
    conn = getConnection()
    try:
        texts = sentencesInDb(conn)
    finally:
        conn.close()
    have = sum(isCached(t, speed) for t in texts)
    print(f"{len(texts)} sentences without a song clip; {have} have {speed} audio, {len(texts) - have} do not.")
    if "--apply" in args:
        cap = int(args[args.index("--limit") + 1]) if "--limit" in args else None
        print(pregenerate(texts, speed, cap))
