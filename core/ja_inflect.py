"""
Minimal Japanese inflector for the multiple-choice cloze (.claude/QUIZ_SUITE_PLAN.md, M2). The blank holds an
inflected token (UniDic splits 挑んだ into 挑ん + だ, so the blank is just 挑ん), and every wrong option has to be
inflected into the same form or the grammar gives the answer away. Forms are UniDic's own cForm strings
("連用形-撥音便"), because that is what the tagger reports for the blanked token.

Only what is needed and checkable: regular godan and ichidan verbs, する-compounds, regular i-adjectives. Anything
else (来る, いい/よい, ある, honorific irregulars, forms not listed here) returns None, and the caller skips that
word or line rather than guess. `scratchpad` verification: every inflected token in the saved lyrics is re-derived
from its lemma and compared (see core/test_ja_inflect.py for the kept cases).
"""

# conj types: ("v5", ending) | ("v5-iku",) | ("v1",) | ("vs",) | ("adj-i",) | None for words that don't inflect here.
_GODAN_ROWS = {   # ending -> (a, i, e, o) row kana
    "う": ("わ", "い", "え", "お"), "く": ("か", "き", "け", "こ"), "ぐ": ("が", "ぎ", "げ", "ご"),
    "す": ("さ", "し", "せ", "そ"), "つ": ("た", "ち", "て", "と"), "ぬ": ("な", "に", "ね", "の"),
    "ぶ": ("ば", "び", "べ", "ぼ"), "む": ("ま", "み", "め", "も"), "る": ("ら", "り", "れ", "ろ"),
}
_GODAN_TAGS = {f"Godan verb with '{k}' ending": e for k, e in
               (("u", "う"), ("ku", "く"), ("gu", "ぐ"), ("su", "す"), ("tsu", "つ"), ("nu", "ぬ"), ("bu", "ぶ"),
                ("mu", "む"), ("ru", "る"))}
_SOKUON = {"う", "つ", "る"}
_HATSUON = {"ぬ", "ぶ", "む"}
_I_ONBIN = {"く", "ぐ"}


def convType(posTags: list, lemma: str):
    """The conjugation class for a word, from its JMdict part-of-speech tags, or None when it doesn't inflect in a
    way this module supports (nouns, na-adjectives, and the irregular verbs listed in the module doc)."""
    tags = list(posTags or ())
    if any("irregular" in t or t.startswith(("Kuru", "su verb", "Yodan")) or "zuru" in t for t in tags):
        return None
    if "Godan verb - Iku/Yuku special class" in tags:
        return ("v5-iku",)
    for t in tags:
        if t in _GODAN_TAGS and lemma.endswith(_GODAN_TAGS[t]):
            return ("v5", _GODAN_TAGS[t])
    if "Ichidan verb" in tags and lemma.endswith("る"):
        return ("v1",)
    if any(t.startswith("suru verb") for t in tags) and lemma.endswith("する") and \
            not any("noun" in t for t in tags):
        return ("vs",)
    if "adjective (keiyoushi)" in tags and lemma.endswith("い"):
        return ("adj-i",)
    return None


def inflects(conj) -> bool:
    return conj is not None


def voicedTe(conj) -> bool:
    """True when this verb's て/た form is voiced (で/だ): ぐ, ぬ, ぶ, む verbs. A sound-change form must be
    followed by the same one, or 飲んた would sit next to 聞いた."""
    return bool(conj) and conj[0] == "v5" and conj[1] in ("ぐ", "ぬ", "ぶ", "む")


def inflect(lemma: str, conj, cForm: str):
    """`lemma` put into UniDic form `cForm` (e.g. "連用形-促音便"), or None if that isn't supported for this class."""
    if conj is None:
        return None
    base, _, sub = cForm.partition("-")
    kind = conj[0]
    stem = lemma[:-1]
    if base == "意志推量形":
        cForm = "意志推量形-一般"          # UniDic gives the volitional no sub-form; normalise it

    if kind == "vs":                       # 愛する / 勉強する style; the する part carries the form
        stem = lemma[:-2]
        forms = {"終止形": "する", "連体形": "する", "連用形-一般": "し", "未然形-一般": "し", "未然形-サ": "さ",
                 "未然形-セ": "せ", "仮定形-一般": "すれ", "意志推量形-一般": "しよう"}
        tail = forms.get(cForm)
        return stem + tail if tail is not None else None

    if kind == "adj-i":
        forms = {"終止形-一般": "い", "連体形-一般": "い", "連用形-一般": "く", "未然形-一般": "かろ",
                 "仮定形-一般": "けれ", "連用形-促音便": "かっ"}
        if cForm == "語幹-一般":
            return stem
        tail = forms.get(cForm)
        return stem + tail if tail is not None else None

    if kind == "v1":
        forms = {"終止形-一般": "る", "連体形-一般": "る", "連用形-一般": "", "未然形-一般": "", "仮定形-一般": "れ",
                 "命令形": "ろ", "意志推量形-一般": "よう"}
        if cForm in ("連用形-促音便", "連用形-撥音便", "連用形-イ音便"):
            return None
        tail = forms.get(cForm)
        return stem + tail if tail is not None else None

    # godan
    ending = "く" if kind == "v5-iku" else conj[1]
    a, i, e, o = _GODAN_ROWS[ending]
    if base in ("終止形", "連体形"):
        return lemma
    if cForm == "連用形-一般":
        return stem + i
    if cForm == "未然形-一般":
        return stem + a
    if cForm == "仮定形-一般":
        return stem + e
    if base == "命令形":
        return stem + e
    if cForm == "意志推量形-一般":
        return stem + o + "う"
    if cForm == "連用形-促音便":
        return stem + "っ" if (ending in _SOKUON or kind == "v5-iku") else None
    if cForm == "連用形-撥音便":
        return stem + "ん" if ending in _HATSUON else None
    if cForm == "連用形-イ音便":
        return stem + "い" if (ending in _I_ONBIN and kind != "v5-iku") else None
    return None
