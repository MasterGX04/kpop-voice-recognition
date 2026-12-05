"""
Grammar cloze drills (Milestone 5 of .claude/FLASHCARD_WEB_UPGRADE_PLAN.md): blank a due word's
own surface span out of one of its real lyric-line occurrences. Deliberately thin - reuses
core.grammar_breakdown.breakdownLine()/core.korean_grammar_breakdown.breakdownLine() completely
unmodified rather than re-tokenizing, matching by LEMMA (the stable dictionary key a vocab_ja/
vocab_ko row is stored under), not by the row's own `surface` column - that's just one example
form, while the real occurrence line may show the word in a different inflected form.

Blanking is a plain first-occurrence string replace of the matched entry's real surface text
within the line, not character-offset splicing - neither breakdownLine() implementation exposes
token offsets externally today, and doing so is unneeded complexity: the only failure mode is the
rare case of the identical surface text appearing twice in one line, which still produces a valid
blank (a different real occurrence of the exact same word-form) - an accepted, documented edge
case, not a bug.
"""

import random

from core import distractors, ja_inflect
from core import grammar_breakdown
from core.grammar_breakdown import breakdownLine as breakdownJapaneseLine
from core.korean_grammar_breakdown import breakdownLine as breakdownKoreanLine

BLANK_MARKER = "＿＿＿＿"


def focusLine(blanked: str, side: int = 9) -> str:
    """A short window of `blanked` around the blank: at most `side` characters either side, cut at a space or punctuation
    when one is close, with … where text was dropped. A whole rap verse around one blank is a memory test, not a word
    test. Lines that already fit come back unchanged."""
    at = blanked.find(BLANK_MARKER)
    if at < 0 or len(blanked) <= len(BLANK_MARKER) + 2 * side + 3:
        return blanked
    breaks = " 　、。，,.!?！？…"

    def snap(pos: int, direction: int) -> int:
        """`pos` moved up to 4 characters in `direction` onto a cut that falls beside a break character, else unchanged."""
        for step in range(5):
            probe = pos + direction * step
            if 0 < probe < len(blanked) and (blanked[probe - 1] in breaks or blanked[probe] in breaks):
                return probe
        return pos

    blankEnd = at + len(BLANK_MARKER)
    start = max(0, at - side)
    end = min(len(blanked), blankEnd + side)
    if start > 0:
        start = min(snap(start, 1), at)       # cut later, i.e. closer to the blank, never past it
    if end < len(blanked):
        end = max(snap(end, -1), blankEnd)    # cut earlier, closer to the blank
    window = blanked[start:end].strip(" 　")
    return ("…" if start > 0 else "") + window + ("…" if end < len(blanked) else "")


def orderOccurrencesForCloze(occurrences: list) -> list:
    """
    Real user feedback: a uniformly random occurrence line made cloze feel like "which song is
    this from" rather than "do you know this word" - a word whose only tested line comes from a
    long, dense, unfamiliar rap verse needs the whole surrounding passage recalled before the
    blank is even attemptable, while a short, already-memorized line (a sung chorus/hook) tests
    the word itself, which is the actual point of a cloze drill.

    Returns `occurrences` reordered shorter-line-first: the shorter half (by lyric_line length,
    rounded up so a single leftover occurrence counts as "short") is shuffled and placed before the
    longer half (also shuffled) - never discarding a word's only occurrence just because it's
    long, only deprioritizing it when a shorter alternative exists. The caller (see
    gui.vocab_review_api.getClozeCardDetail) still tries every entry in order until one actually
    produces a valid cloze card, so this only changes WHICH one is tried first, never whether a
    word with no short occurrence at all can still be quizzed.
    """
    if not occurrences:
        return []

    ranked = sorted(occurrences, key=lambda o: len(o.get("lyricLine") or ""))
    mid = (len(ranked) + 1) // 2
    shorter, longer = ranked[:mid], ranked[mid:]
    random.shuffle(shorter)
    random.shuffle(longer)
    return shorter + longer


def buildClozeCard(language: str, lemma: str, lyricLine: str):
    """
    Returns {"blankedLine", "answerSurface", "gloss"} for the first content entry in `lyricLine`
    whose lemma matches `lemma`, or None if no entry in this line matches (the caller should try
    another real occurrence of the same word - see gui.vocab_review_api.getClozeCardDetail()).
    """
    breakdown = breakdownJapaneseLine if language == "Japanese" else breakdownKoreanLine
    entries = breakdown(lyricLine)
    match = next((e for e in entries if e["role"] == "content" and e["lemma"] == lemma), None)
    if match is None:
        return None

    surface = match["surface"]
    blanked = lyricLine.replace(surface, BLANK_MARKER, 1)
    return {
        "blankedLine": blanked,
        "focusLine": focusLine(blanked),
        "answerSurface": surface,
        "gloss": match.get("gloss"),
    }


_TERMINAL_FORMS = ("終止形", "連体形")


def _tokenForm(lyricLine: str, surface: str, lemma: str):
    """UniDic's cForm for the token that is `surface` / `lemma` in this line ("連用形-撥音便"), or None."""
    for word in grammar_breakdown.getTagger()(grammar_breakdown.normalizeVariantKanji(lyricLine)):
        if word.surface == surface and grammar_breakdown._lemmaOf(word) == lemma:
            cForm = getattr(word.feature, "cForm", None)
            return cForm if cForm and cForm != "*" else None
    return None


def _firstGloss(glosses) -> str:
    if isinstance(glosses, str):
        return glosses
    return "; ".join((glosses or [])[:2])


def buildClozeChoiceCard(language: str, lemma: str, lyricLine: str, n: int = 3, rng=None):
    """
    Multiple-choice version of buildClozeCard() (.claude/QUIZ_SUITE_PLAN.md, M2): the same blanked line plus
    `choices` (the answer and up to `n` wrong options, shuffled) and `answerIndex`. Japanese only.

    The wrong options are inflected into the blank's own form, otherwise 食べ next to 飲む gives the answer away. That
    is only done when it can be PROVEN right: the answer's own surface must be reproduced exactly from its lemma and
    UniDic form by core.ja_inflect, so a spelling variant (いる for 居る), a potential form, or an irregular verb makes
    this return None and the caller tries another occurrence or falls back to the typed cloze. Also None when fewer
    than two believable wrong options exist (a 2-option question is guessable).
    """
    if language != "Japanese":
        return None
    card = buildClozeCard(language, lemma, lyricLine)
    if card is None or BLANK_MARKER not in card["blankedLine"]:
        return None

    surface = card["answerSurface"]
    entries = distractors._loadJmdict().get(lemma)
    sense = entries[0]["senses"][0] if entries else None
    conj = ja_inflect.convType(sense["pos"], lemma) if sense else None
    cForm = _tokenForm(lyricLine, surface, lemma)

    readings = [distractors._toHiragana(r) for r in entries[0]["readings"]] if entries else []

    def inflectedTransform(spell):
        """Options inflected into the blank's form, or None if the answer's own surface can't be reproduced that way.
        `spell(w)` gives the dictionary spelling to inflect: the lemma itself, or its kana reading."""
        soundChange = cForm.partition("-")[2] in ("促音便", "撥音便", "イ音便")
        answerVoiced = ja_inflect.voicedTe(conj)

        def transform(w):
            text = ja_inflect.inflect(spell(w), w["conj"], cForm)
            if text is None or (soundChange and ja_inflect.voicedTe(w["conj"]) != answerVoiced):
                return None                                 # 飲んた beside 聞いた: た/だ would give it away
            return text
        return transform

    transform = None
    if surface == lemma and (cForm is None or cForm.startswith(_TERMINAL_FORMS) or conj is None):
        transform = lambda w: w["lemma"]                    # dictionary form (or a word that doesn't inflect)
    elif conj is not None and cForm and ja_inflect.inflect(lemma, conj, cForm) == surface:
        transform = inflectedTransform(lambda w: w["lemma"])
    elif distractors._isKanaOnly(surface):
        # The line spells a kanji word in kana (一人 -> ひとり): show every option in kana too, or the lone kanji
        # option would be the answer's mirror image.
        if conj is None and surface in readings:
            transform = lambda w: distractors._toHiragana(w["reading"])
        elif conj is not None and cForm and any(ja_inflect.inflect(r, conj, cForm) == surface for r in readings):
            transform = inflectedTransform(lambda w: distractors._toHiragana(w["reading"]))
    if transform is None:
        return None

    wrong = distractors.buildDistractors("word", language, lemma, n=n, rng=rng, transform=transform)
    wrong = [d for d in wrong if d["text"] != surface]
    if len(wrong) < 2:
        return None

    answer = {"text": surface, "reading": entries[0]["readings"][0] if entries else None,
              "gloss": card.get("gloss") or _firstGloss(sense["gloss"] if sense else None),
              "why": "correct", "correct": True}
    choices = [answer] + [{"text": d["text"], "reading": d["reading"], "gloss": _firstGloss(d["gloss"]),
                           "why": d["why"], "correct": False} for d in wrong]
    (rng or random).shuffle(choices)
    card["choices"] = choices
    card["answerIndex"] = next(i for i, c in enumerate(choices) if c["correct"])
    return card
