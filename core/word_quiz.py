"""
The second and third question types on a Reading card (.claude/QUIZ_SUITE_PLAN.md, M4):

  "word"        You see the kana and the English meaning and pick the right kanji word. The meaning is always
                shown, because a homophone is a second right answer without it. Wrong options: homophones, words
                sharing a kanji, words of the same type and level.
  "falseFriend" You see a word whose characters mean something else in Mandarin and pick its real Japanese meaning.
                The tempting wrong answer is the Mandarin sense (data/false_friends.json); the rest are meanings
                of other, similar words. Only for lemmas on that list.

Both return {"type", "label", "prompt", "choices": [{text, why, correct, ...}], "answerIndex"}, or None when no good
question exists. `prompt` is the text to show instead of the word, or None to keep showing the word.
"""

import random

from core import distractors, false_friends

MIN_WRONG = 2


def _glossText(glosses, limit: int = 2) -> str:
    if isinstance(glosses, str):
        return glosses
    return "; ".join(g for g in (glosses or [])[:limit] if g)


def _finish(kind, label, prompt, answer, wrong, rng):
    if len(wrong) < MIN_WRONG:
        return None
    choices = [dict(answer, correct=True, why="correct")] + [dict(w, correct=False) for w in wrong]
    (rng or random).shuffle(choices)
    return {"type": kind, "label": label, "prompt": prompt, "choices": choices,
            "answerIndex": next(i for i, c in enumerate(choices) if c["correct"])}


def buildWordChoices(language: str, lemma: str, reading: str, gloss, n: int = 3, rng=None):
    if language != "Japanese" or not reading or not distractors._kanjiOf(lemma) or not _glossText(gloss):
        return None
    readingKana = distractors._toHiragana(reading)
    glossList = [gloss] if isinstance(gloss, str) else list(gloss)
    found = distractors.buildDistractors(
        "word", language, lemma, {"reading": readingKana, "gloss": glossList}, n=n, rng=rng,
        strategies=("homophone", "sharedKanji", "posLevel"))
    wrong = [{"text": d["text"], "reading": d["reading"], "gloss": _glossText(d["gloss"], 1), "why": d["why"]}
             for d in found]
    answer = {"text": lemma, "reading": readingKana, "gloss": _glossText(glossList, 1)}
    return _finish("word", "Which word is this?", f"{readingKana}  —  {_glossText(glossList)}", answer, wrong, rng)


def buildFalseFriendChoices(language: str, lemma: str, gloss, n: int = 3, rng=None):
    entry = false_friends.get(lemma) if language == "Japanese" else None
    meaning = _glossText(gloss)
    if entry is None or not meaning:
        return None
    wrong = [{"text": entry["zh"], "why": "what these characters mean in Mandarin"}]
    taken = {meaning.lower(), entry["zh"].lower()}
    glossList = [gloss] if isinstance(gloss, str) else list(gloss)
    others = distractors.buildDistractors("word", language, lemma, {"gloss": glossList}, n=n + 2, rng=rng,
                                          strategies=("sharedKanji", "posLevel"))
    for d in others:
        text = _glossText(d["gloss"])
        if text and text.lower() not in taken and len(wrong) < n:
            taken.add(text.lower())
            wrong.append({"text": text, "why": f"the meaning of {d['text']} ({d['reading']})"})
    answer = {"text": meaning}
    return _finish("falseFriend", "What does this mean in Japanese?", None, answer, wrong, rng)


def buildQuestion(language: str, lemma: str, reading: str, gloss, rng=None):
    """
    One question for a Reading card, picking the type at random. A false-friend word gets the false-friend question
    about half the time, since that is the one most worth repeating. Types that can't be built for this word are
    skipped; None when none can (the page then shows the plain card).
    """
    from core import reading_quiz
    rng = rng or random.Random()
    order = ["reading", "word"]
    rng.shuffle(order)
    if false_friends.get(lemma) and rng.random() < 0.5:
        order.insert(0, "falseFriend")
    elif false_friends.get(lemma):
        order.append("falseFriend")

    for kind in order:
        if kind == "falseFriend":
            q = buildFalseFriendChoices(language, lemma, gloss, rng=rng)
        elif kind == "word":
            q = buildWordChoices(language, lemma, reading, gloss, rng=rng)
        else:
            q = reading_quiz.buildReadingChoices(language, lemma, reading, rng=rng)
            if q:
                q = {"type": "reading", "label": "How is this read?", "prompt": None, **q}
        if q:
            return q
    return None
