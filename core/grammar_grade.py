"""
Grades a TYPED answer to a Grammar ("Parse it") question: the learner is shown a word and a named form and types the form.
No string matching against one answer. Instead the typed text is compared, as hiragana, with EVERY form the rules can build for
that word (core.verb_chain.allChains), so the grader knows not only that an answer is wrong but WHICH grammar it actually is.

  - exactly the target, or the target with only sound slips (で for て, か for が, し for じ, つ for っ ...)  -> 100%, minus 5% per slip
    (at most 20%): the grammar is right, only the spelling of a sound is off
  - a different real form (味わわせない when 味わわせなかった was asked)  -> at most 65%, scaled by how many of the asked grammar
    points it still contains (causative + negative kept, past lost); the lost points are what the tally counts as wrong
  - not any form we know -> partial credit by how many kana would have to change, capped at 85% (60% when the nearest real form
    is a different one), and every asked grammar point counts as missed
"""

import re
import unicodedata

from core import japanese_utils, verb_chain

# Sound pairs that count as a slip, not a grammar change. Voicing (k/g, s/z, t/d, h/b/p), the じ/ぢ and ず/づ homophones, and
# a small kana typed big.
_PAIRS = ("かが きぎ くぐ けげ こご さざ しじ すず せぜ そぞ ただ ちぢ つづ てで とど はば はぱ ばぱ ひび ひぴ びぴ ふぶ ふぷ ぶぷ "
          "へべ へぺ べぺ ほぼ ほぽ ぼぽ じぢ ずづ っつ ゃや ゅゆ ょよ").split()
_SLIP = {(a, b) for a, b in _PAIRS} | {(b, a) for a, b in _PAIRS}

SLIP_COST = 0.25
SLIP_PENALTY = 5          # percentage points per slip
MAX_SLIP_PENALTY = 20
WRONG_FORM_CEILING = 65   # a real but different form
UNKNOWN_CEILING = 85      # not a real form: a few kana off the right one
UNKNOWN_OTHER_CEILING = 60

_readingCache = {}


def toKana(text: str) -> str:
    """Hiragana reading of `text` (kanji read by the tagger, katakana folded to hiragana), no spaces."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"\s+", "", text)
    if not text:
        return ""
    hit = _readingCache.get(text)
    if hit is None:
        hit = japanese_utils.kanjiLineToReading(text, "hiragana").replace(" ", "")
        if len(_readingCache) > 4000:
            _readingCache.clear()
        _readingCache[text] = hit
    return hit


def align(typed: str, expected: str):
    """Weighted edit distance between two kana strings: (cost, slips, hardEdits). A sound slip costs SLIP_COST, any other
    substitution / missing / extra kana costs 1. `slips` is [(typedKana, expectedKana)] along the cheapest path."""
    n, m = len(typed), len(expected)
    dist = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dist[i][0] = float(i)
    for j in range(1, m + 1):
        dist[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a, b = typed[i - 1], expected[j - 1]
            sub = 0.0 if a == b else (SLIP_COST if (a, b) in _SLIP else 1.0)
            dist[i][j] = min(dist[i - 1][j - 1] + sub, dist[i - 1][j] + 1.0, dist[i][j - 1] + 1.0)
    slips, hard = [], 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            a, b = typed[i - 1], expected[j - 1]
            sub = 0.0 if a == b else (SLIP_COST if (a, b) in _SLIP else 1.0)
            if abs(dist[i][j] - (dist[i - 1][j - 1] + sub)) < 1e-9:
                if a != b:
                    if sub == SLIP_COST:
                        slips.append((a, b))
                    else:
                        hard += 1
                i, j = i - 1, j - 1
                continue
        if i > 0 and abs(dist[i][j] - (dist[i - 1][j] + 1.0)) < 1e-9:
            hard += 1
            i -= 1
        else:
            hard += 1
            j -= 1
    slips.reverse()
    return dist[n][m], slips, hard


def _jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def _slipText(slips) -> str:
    return ", ".join(f"{t} for {e}" for t, e in slips)


def grade(typed: str, target: verb_chain.Chain, pool: list) -> dict:
    """
    Grade `typed` against `target`, using `pool` (every chain for the same word, target included) to recognise other forms.
    Returns {score 0-100, verdict, message, typed, typedKana, expectedKana, slips: [{typed, expected}], matched (label of the
    form the learner actually wrote, or None), rightPoints, wrongPoints}.
    verdict: "perfect" | "typo" | "otherForm" | "close" | "wrong" | "empty".
    """
    typed = unicodedata.normalize("NFKC", typed or "").strip()
    expectedKana = toKana(target.surface)
    base = {"typed": typed, "typedKana": "", "expectedKana": expectedKana, "slips": [], "matched": None,
            "rightPoints": [], "wrongPoints": list(target.points)}
    if not typed:
        return {**base, "score": 0, "verdict": "empty", "message": "Nothing typed."}
    if typed == target.surface or typed in target.alts:
        return {**base, "typedKana": expectedKana, "score": 100, "verdict": "perfect", "message": "Exactly right.",
                "rightPoints": list(target.points), "wrongPoints": []}

    typedKana = toKana(typed)
    base["typedKana"] = typedKana
    scored = []                                   # (cost, slips, hard, chain) for every chain in the pool
    for chain in pool:
        # a form can have several accepted spellings (ではない / じゃない): take the closest
        cost, slips, hard = min((align(typedKana, toKana(f)) for f in (chain.surface, *chain.alts)), key=lambda r: r[0])
        scored.append((cost, slips, hard, chain))

    def result(score, verdict, message, slips=(), matched=None, chain=None):
        right = [p for p in target.points if chain and p in chain.points]
        wrong = [p for p in target.points if p not in right]
        return {**base, "score": int(round(max(0, min(100, score)))), "verdict": verdict, "message": message,
                "slips": [{"typed": t, "expected": e} for t, e in slips], "matched": matched,
                "rightPoints": right, "wrongPoints": wrong}

    # Forms the learner wrote with at most sound slips. The target wins any tie (several forms can share a spelling).
    exact = [s for s in scored if s[2] == 0]
    for cost, slips, hard, chain in exact:
        if chain.surface == target.surface:
            penalty = min(MAX_SLIP_PENALTY, SLIP_PENALTY * len(slips))
            if not slips:        # same sound as the target, spelled another way (kanji vs kana): fully right
                return result(100, "perfect", "Right - same word, spelled differently.", chain=target)
            return result(100 - penalty, "typo", f"Right form. Only sound slips ({_slipText(slips)}): -{penalty}%.",
                          slips, chain=target)
    if exact:
        cost, slips, hard, chain = min(exact, key=lambda s: (s[0], -_jaccard(s[3].points, target.points)))
        share = _jaccard(chain.points, target.points)
        penalty = min(MAX_SLIP_PENALTY, SLIP_PENALTY * len(slips))
        score = WRONG_FORM_CEILING * share - penalty
        msg = f"That is a real form, but it is: {chain.labelText}. The question asked for: {target.labelText}."
        if slips:
            msg += f" (Also sound slips: {_slipText(slips)}.)"
        return result(score, "otherForm", msg, slips, matched=chain.labelText, chain=chain)

    # Not any form we can build: credit by how close it is to the asked form.
    costT, slipsT, _hardT = align(typedKana, expectedKana)
    nearest = min(scored, key=lambda s: (s[0], 0 if s[3].surface == target.surface else 1))
    length = max(len(expectedKana), 1)
    score = min(UNKNOWN_CEILING, 100 * max(0.0, 1 - costT / length))
    if nearest[3].surface != target.surface:
        score = min(score, UNKNOWN_OTHER_CEILING)
    verdict = "close" if score >= 50 else "wrong"
    msg = f"Not a form of this word that I recognise. Expected {target.surface}."
    if "ないでした" in typedKana:
        msg = ("Not a form of this word that I recognise. 〜ないでした mixes two patterns: でした can't follow ない. "
               "The polite past of 'not' is built differently, depending on whether the word acts like a noun / な-adjective "
               f"or an い-adjective. Expected {target.surface}.")
    return result(score, verdict, msg, slipsT, chain=None)
