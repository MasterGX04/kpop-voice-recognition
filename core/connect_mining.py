"""
Turn one Japanese sentence into a Connect bank entry, or reject it. Shared by data/connect_sentences/build.py (Tatoeba) and
core/connect_gemini.py (sentences Gemini writes), so both go through exactly the same checks and a Gemini sentence is trusted only
as far as the local tagger confirms it.

An entry is a sentence with exactly ONE clause link (UniDic 接続助詞 から ので けど けれど が のに し ば ながら, plus たら and ても) and a
real clause on each side. `a` / `b` are the text before / after the link, `aPlain` the first clause as a standalone sentence (降っ+たら becomes
降る, 静かな+ので becomes 静かだ), see core/connect_corpus.py for how they become questions.
"""

import re

from core import jlpt_levels

LINKS = {"から", "ので", "けど", "けれど", "けれども", "が", "のに", "し"}
_RANK = {"N5": 0, "N4": 1, "N3": 2, "N2": 3, "N1": 4}
_CONTENT = ("名詞", "動詞", "形容詞", "副詞", "形状詞")
_END_PUNCT = "。！？!?…"
_POLITE_OPENERS = ("すみません", "すいません", "失礼", "恐れ入", "申し訳", "お忙しい", "お手数", "悪いんです", "あの", "ちょっと")
_NOT_NODE = {"は", "も", "あっ", "あり", "ある", "あれ", "なく", "ない", "なかっ", "し", "さえ", "すら"}
_PLAIN_BEFORE = {"たら", "ば", "ながら", "ても"}      # these follow a changed form (降っ+たら, 安けれ+ば, 聞き+ながら, 高く+ても)
_LATIN = re.compile(r"[A-Za-z0-9０-９]")


def level(tokens):
    """(worst JLPT rank 0-4 among the content words, how many have no level). Proper nouns are ignored."""
    worst, unknown = 0, 0
    for t in tokens:
        f = t.feature
        if f.pos1 not in _CONTENT or f.pos2 in ("固有名詞", "数詞") or f.pos1 == "名詞" and f.pos2 == "代名詞":
            continue
        lemma = f.lemma.split("-")[0] if f.lemma else t.surface
        found = jlpt_levels.getVocabLevel(lemma) or jlpt_levels.getVocabLevel(t.surface)
        if found in _RANK:
            worst = max(worst, _RANK[found])
        else:
            unknown += 1
    return worst, unknown


def findLinks(tokens):
    """[(index of the first token, tokens it spans, link text)] for every clause link in the sentence. ので is の + で and のに is の + に
    in UniDic, ても is て + も, and たら is one auxiliary token; the rest are particles tagged 接続助詞."""
    found = []
    for i, t in enumerate(tokens):
        f = t.feature
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if f.pos1 == "助詞" and f.pos2 == "接続助詞" and t.surface in LINKS | {"ば", "ながら"}:
            found.append((i, 1, t.surface))
        elif t.surface == "たら" and f.pos1 == "助動詞" and (f.cForm or "").startswith("仮定形"):
            found.append((i, 1, "たら"))
        elif t.surface == "の" and f.pos2 == "準体助詞" and nxt is not None:
            after = tokens[i + 2].surface if i + 2 < len(tokens) else ""
            if nxt.surface == "で" and nxt.feature.pos1 == "助動詞" and after not in _NOT_NODE:
                found.append((i, 2, "ので"))          # not のではない / のであって: that で is だ's 'is', not 'because'
            elif nxt.surface == "に" and nxt.feature.pos1 == "助詞":
                found.append((i, 2, "のに"))
        elif t.surface == "て" and f.pos2 == "接続助詞" and nxt is not None and nxt.surface == "も" and nxt.feature.pos2 == "係助詞":
            found.append((i, 2, "ても"))
    return found


def plainClause(tokens, i, link):
    """The text before the link as a standalone clause (plain form), or None when it cannot be rebuilt safely. Where the particle
    follows a changed form (降っ+たら) the last word goes back to its dictionary spelling (降る): UniDic's 書字形基本形, which keeps the
    sentence's own kanji. 静かな+ので becomes 静かだ."""
    prefix = "".join(t.surface for t in tokens[:i])
    prev = tokens[i - 1]
    if link in _PLAIN_BEFORE:
        base = prev.feature.orthBase
        if prev.feature.pos1 not in ("動詞", "形容詞", "助動詞") or not base or base == "*":
            return None
        return "".join(t.surface for t in tokens[:i - 1]) + base
    if link in ("ので", "のに") and prev.surface == "な" and prev.feature.pos1 == "助動詞":
        return "".join(t.surface for t in tokens[:i - 1]) + "だ"
    return prefix


def entryFromSentence(tagger, ja: str, en: str, maxLen: int = 34, wantLink: str = None):
    """The bank entry for `ja` (translation `en`), or None. `wantLink` additionally requires that exact link."""
    ja = (ja or "").strip()
    if not 8 <= len(ja) <= maxLen or _LATIN.search(ja):
        return None
    tokens = list(tagger(ja))
    if "".join(t.surface for t in tokens) != ja:
        return None
    hits = findLinks(tokens)
    if len(hits) != 1:
        return None
    i, span, link = hits[0]
    if wantLink and link != wantLink:
        return None
    after = [t for t in tokens[i + span:] if t.feature.pos1 != "補助記号"]
    if i < 2 or len(after) < 2:                             # real clauses on both sides (not a trailing のですが。)
        return None
    prev = tokens[i - 1]
    if prev.feature.pos1 == "補助記号" or prev.surface == "の":
        return None
    a = "".join(t.surface for t in tokens[:i])
    b = "".join(t.surface for t in tokens[i + span:]).lstrip("、,")
    if not a or not b.rstrip(_END_PUNCT):
        return None
    aPlain = plainClause(tokens, i, link)                   # the first clause as a standalone sentence, for the Join question
    if aPlain is None:
        return None
    if link == "ば" and a.endswith("なけれ") or link == "ても" and (
            b.startswith(("いい", "よい", "よろしい", "かまわ", "構わ", "構い", "大丈夫", "結構")) or a.endswith(("どう", "どうし", "と", "どんなに"))):
        return None                                         # なければ(ならない), てもいい, どうしても are set phrases, not 'if' / 'even if'
    if any(ch in a for ch in "。！？!?") or any(ch in b[:-1] for ch in "。！？!?"):
        return None                                         # the link sits across two sentences (だ|から after a full stop)
    if a.startswith(_POLITE_OPENERS):
        return None                                         # すみませんが... is a polite opener, not two linked ideas
    worst, unknown = level(tokens)
    return {
        "ja": ja, "en": (en or "").strip(), "a": a, "aPlain": aPlain, "b": b, "link": link,
        "prev": prev.feature.pos1 + "/" + (prev.feature.cForm or "*"),     # what the linking particle follows, for option filtering
        "prevText": prev.surface,
        "level": worst, "unknown": unknown,
    }
