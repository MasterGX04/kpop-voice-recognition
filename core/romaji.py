"""
Romaji -> hiragana for searching a name's reading (core/name_readings.py): type "myoui", "Sana" or "takamaki an" and get みょうい, さな,
たかまき あん. Accepts Hepburn and Kunrei spellings (shi/si, chi/ti, tsu/tu, fu/hu, ji/zi...), a doubled consonant for っ (kitte), "nn" or
"n'" for ん, "ltu"/"xtu" for a small っ, and macron vowels (ō -> おう). Anything that is not romaji (kana, kanji, spaces) passes through.
"""

import re

_BASE = {
    "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お",
    "ka": "か", "ki": "き", "ku": "く", "ke": "け", "ko": "こ",
    "sa": "さ", "shi": "し", "si": "し", "su": "す", "se": "せ", "so": "そ",
    "ta": "た", "chi": "ち", "ti": "ち", "tsu": "つ", "tu": "つ", "te": "て", "to": "と",
    "na": "な", "ni": "に", "nu": "ぬ", "ne": "ね", "no": "の",
    "ha": "は", "hi": "ひ", "fu": "ふ", "hu": "ふ", "he": "へ", "ho": "ほ",
    "ma": "ま", "mi": "み", "mu": "む", "me": "め", "mo": "も",
    "ya": "や", "yu": "ゆ", "yo": "よ",
    "ra": "ら", "ri": "り", "ru": "る", "re": "れ", "ro": "ろ",
    "wa": "わ", "wi": "ゐ", "we": "ゑ", "wo": "を",
    "ga": "が", "gi": "ぎ", "gu": "ぐ", "ge": "げ", "go": "ご",
    "za": "ざ", "ji": "じ", "zi": "じ", "zu": "ず", "ze": "ぜ", "zo": "ぞ",
    "da": "だ", "di": "ぢ", "du": "づ", "de": "で", "do": "ど",
    "ba": "ば", "bi": "び", "bu": "ぶ", "be": "べ", "bo": "ぼ",
    "pa": "ぱ", "pi": "ぴ", "pu": "ぷ", "pe": "ぺ", "po": "ぽ",
    "kya": "きゃ", "kyu": "きゅ", "kyo": "きょ",
    "sha": "しゃ", "shu": "しゅ", "sho": "しょ", "sya": "しゃ", "syu": "しゅ", "syo": "しょ",
    "cha": "ちゃ", "chu": "ちゅ", "cho": "ちょ", "tya": "ちゃ", "tyu": "ちゅ", "tyo": "ちょ",
    "nya": "にゃ", "nyu": "にゅ", "nyo": "にょ",
    "hya": "ひゃ", "hyu": "ひゅ", "hyo": "ひょ",
    "mya": "みゃ", "myu": "みゅ", "myo": "みょ",
    "rya": "りゃ", "ryu": "りゅ", "ryo": "りょ",
    "gya": "ぎゃ", "gyu": "ぎゅ", "gyo": "ぎょ",
    "ja": "じゃ", "ju": "じゅ", "jo": "じょ", "jya": "じゃ", "jyu": "じゅ", "jyo": "じょ",
    "zya": "じゃ", "zyu": "じゅ", "zyo": "じょ",
    "bya": "びゃ", "byu": "びゅ", "byo": "びょ",
    "pya": "ぴゃ", "pyu": "ぴゅ", "pyo": "ぴょ",
    "dya": "ぢゃ", "dyu": "ぢゅ", "dyo": "ぢょ",
    "ltu": "っ", "xtu": "っ", "ltsu": "っ", "xtsu": "っ",
}
_MACRON = {"ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "ou", "Ā": "aa", "Ī": "ii", "Ū": "uu", "Ē": "ee", "Ō": "ou"}
_VOWELS = "aiueo"
_MAX = max(len(k) for k in _BASE)


def romajiToHiragana(text: str) -> str:
    """Convert the romaji in `text` to hiragana; everything that is not a romaji letter is left as it is."""
    text = "".join(_MACRON.get(ch, ch) for ch in (text or ""))
    text = text.lower()
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if not ("a" <= ch <= "z"):
            if ch not in "-'":                         # a hyphen / apostrophe only separates syllables (myou-i, shin'ichi)
                out.append(ch)
            i += 1
            continue
        # ん: "n'" , "nn" or "n" before a consonant / at the end (but not before a vowel or y, which start na / nya...)
        if ch == "n":
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if nxt == "'":
                out.append("ん")
                i += 2
                continue
            if nxt == "n":
                after = text[i + 2] if i + 2 < len(text) else ""
                out.append("ん")
                i += 1 if after and (after in _VOWELS or after == "y") else 2   # konnichiwa: the 2nd n starts に
                continue
            if nxt == "" or (nxt.isalpha() and nxt not in _VOWELS and nxt != "y"):
                out.append("ん")
                i += 1
                continue
        # っ: a doubled consonant (kitte, zappa); "tch" as in matcha
        if i + 1 < len(text) and ch == text[i + 1] and ch not in _VOWELS + "n" and ch.isalpha():
            out.append("っ")
            i += 1
            continue
        if ch == "t" and text[i + 1:i + 3] == "ch":
            out.append("っ")
            i += 1
            continue
        for size in range(min(_MAX, len(text) - i), 0, -1):
            piece = text[i:i + size]
            if piece in _BASE:
                out.append(_BASE[piece])
                i += size
                break
        else:
            out.append(ch)                              # a letter that is not part of any syllable: keep it visible
            i += 1
    return "".join(out)


def toHiraganaQuery(text: str) -> str:
    """What to look up for a typed reading: romaji -> hiragana, katakana -> hiragana, spaces and long-vowel marks dropped."""
    text = (text or "").strip()
    if re.search(r"[A-Za-zāīūēōĀĪŪĒŌ]", text):
        text = romajiToHiragana(text)
    text = "".join(chr(ord(ch) - 0x60) if "ァ" <= ch <= "ヶ" else ch for ch in text)
    return re.sub(r"[\s・･]+", "", text)
