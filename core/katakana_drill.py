"""
Katakana drill (typed romaji). Two kinds of question, both answered by TYPING the romaji - never multiple choice:
  "char": one katakana picked from the look-alike groups (シ/ツ/ソ/ン, ク/ケ/タ, ...), so the pairs that get confused
          are asked far more often than the easy ones;
  "word": the katakana spelling of a word from the learner's own lyrics (core.vocab_store_ja), made by transliterating
          its reading - the point is recognising the characters, not matching real English loanword spellings.
Grading is lenient about romanisation system and long vowels (si = shi, tu = tsu, ou = o): the drill tests whether the
characters were recognised, not spelling conventions.
"""

import random
import re

LOOKALIKES = [
    "シツソン", "クケタ", "ノメヌ", "ウワフ", "コユヨ", "アマム", "ナメス", "チテサ", "ルレロ", "ラワ",
    "ハバパ", "ヒビピ", "フブプ", "ヘベペ", "ホボポ", "カガ", "キギ", "ケゲ", "セゼ", "トド",
]
_EASY = "アイエオキニミリレヘモヤユヨ"          # filler so the look-alikes are not the only characters ever shown
MAX_WORD_KANA = 7
_PAIR_NOTE = {                                # how to tell the usual suspects apart
    "シツ": "シ (shi) strokes lean up and right; ツ (tsu) strokes point down.",
    "ソン": "ソ (so) is a short slash then a long one; ン (n) is a dot then a long sweep.",
}


def hiraToKata(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in text)


_kakasi = None


def romajiOf(katakana: str) -> str:
    """Hepburn romaji for a katakana string, long-vowel marks and small tsu included (pykakasi)."""
    global _kakasi
    if _kakasi is None:
        import pykakasi
        _kakasi = pykakasi.kakasi()
    return "".join(item["hepburn"] for item in _kakasi.convert(katakana))


_MACRONS = str.maketrans("āīūēō", "aiueo")
_SOUND_RULES = [                              # applied in order: Hepburn spellings -> one loose spelling
    (r"tch", "tt"), (r"shi", "si"), (r"chi", "ti"), (r"tsu", "tu"), (r"fu", "hu"), (r"ji", "zi"), (r"dzu", "zu"),
    (r"sh([aueo])", r"sy\1"), (r"ch([aueo])", r"ty\1"), (r"j([aueo])", r"zy\1"), (r"wo", "o"),
]


def canon(romaji: str) -> str:
    """Loose form of a romaji string, so spelling-system and long-vowel differences compare equal."""
    s = re.sub(r"[\s'’\-.・]", "", romaji.lower()).translate(_MACRONS)
    for pattern, repl in _SOUND_RULES:
        s = re.sub(pattern, repl, s)
    s = s.replace("ou", "o")
    return re.sub(r"([aeiou])\1+", r"\1", s)


def isCorrect(expected: str, typed: str) -> bool:
    return bool(typed.strip()) and canon(typed) == canon(expected)


def groupOf(char: str):
    return next((g for g in LOOKALIKES if char in g), None)


def charQuestion(rng=random) -> dict:
    pool = LOOKALIKES if rng.random() < 0.8 else None
    char = rng.choice("".join(pool)) if pool else rng.choice(_EASY)
    group = groupOf(char)
    return {"type": "char", "prompt": char, "answer": romajiOf(char), "lookalikes": group or "",
            "note": _lookalikeNote(char, group), "lemma": ""}


def _lookalikeNote(char: str, group) -> str:
    if not group:
        return ""
    others = " ".join(f"{c} {romajiOf(c)}" for c in group if c != char)
    tip = next((t for pair, t in _PAIR_NOTE.items() if char in pair), "")
    return f"Look-alikes: {others}. {tip}".strip()


def wordQuestion(words: list, rng=random):
    """`words`: [{"lemma", "reading"}]. A word whose reading is short enough, spelled in katakana. None if no word fits."""
    fits = [w for w in words if 1 < len(w["reading"]) <= MAX_WORD_KANA]
    if not fits:
        return None
    word = rng.choice(fits)
    kata = hiraToKata(word["reading"])
    return {"type": "word", "prompt": kata, "answer": romajiOf(kata), "lookalikes": "", "note": "", "lemma": word["lemma"]}


def buildQuestion(words: list, mode: str = "mix", rng=random) -> dict:
    """mode: "mix" (about 40% single characters), "chars" (look-alikes only) or "words" (lyric words only)."""
    if mode == "chars":
        return charQuestion(rng)
    if mode == "words" or (mode == "mix" and rng.random() >= 0.4):
        return wordQuestion(words, rng) or charQuestion(rng)
    return charQuestion(rng)


def toKatakanaChoices(question: dict) -> dict:
    """Show a Reading-track multiple-choice question's options in katakana instead of hiragana (the answer index and
    each choice's meaning are unchanged, so nothing else needs to know)."""
    out = dict(question)
    out["choices"] = [{**c, "text": hiraToKata(c["text"])} for c in question["choices"]]
    out["script"] = "katakana"
    return out
