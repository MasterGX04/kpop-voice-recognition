"""
Kanji -> reading multiple choice (.claude/QUIZ_SUITE_PLAN.md, M3). The Reading track card shows a word and the
learner picks its reading from options that are the confusions a Mandarin reader actually makes: another on'yomi or
kun'yomi of one kanji, a dropped or added long vowel, small tsu, voicing (see core.distractors, kind "reading").
Japanese only; words without kanji have nothing to confuse and return None.
"""

import random

from core import distractors

MIN_WRONG = 2   # a two-option question is a coin flip, so the caller falls back to the plain card instead


def buildReadingChoices(language: str, lemma: str, reading: str, n: int = 3, rng=None):
    """
    {"choices": [{text, why, correct}], "answerIndex"} for a Reading card, or None when no good question exists
    (not Japanese, no kanji in `lemma`, no reading, or fewer than MIN_WRONG believable wrong readings).
    The answer is shown in hiragana whatever script `reading` was stored in, so the script never gives it away.
    """
    if language != "Japanese" or not reading or not distractors._kanjiOf(lemma):
        return None
    answer = distractors._toHiragana(reading)
    wrong = distractors.buildDistractors("reading", language, answer, {"surface": lemma}, n=n, rng=rng)
    if len(wrong) < MIN_WRONG:
        return None
    choices = [{"text": answer, "why": "correct", "correct": True}] + [
        {"text": d["text"], "why": d["why"], "correct": False} for d in wrong]
    (rng or random).shuffle(choices)
    return {"choices": choices, "answerIndex": next(i for i, c in enumerate(choices) if c["correct"])}
