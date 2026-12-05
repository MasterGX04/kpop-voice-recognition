"""
Connect questions made from REAL sentences (data/connect_sentences/sentences.json, mined from Tatoeba by build.py there).

Every bank entry is one sentence with exactly one clause-linking particle, already cut into a (before) and b (after):
  pick  the particle is blanked out ("寝坊した ＿＿＿ 学校に遅刻した。") and the English translation is shown, so the blank has ONE
        answer. Wrong options come from other relations, never a synonym of the answer (から next to ので, けど next to が),
        and never one that would also fit: し is not offered against から, and から is not offered against し.
  join  the two halves are handed over and the learner types the sentence again with the named particle.

Chinese is Traditional (繁體). Sentences are CC BY 2.0 FR from tatoeba.org; each question carries its sentence number.
"""

import json
import os
import random

from core import connect_quiz

_BANK_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "connect_sentences", "sentences.json")
_bank = None

# particle -> (relation class, English, Traditional Chinese, note)
PARTICLES = {
    "から": ("reason", "because / so", "因為 / 所以",
             "Reason + から. The reason comes FIRST and から sits after it. Chinese 因為…所以… needs two words; Japanese uses one."),
    "ので": ("reason", "because / so (softer)", "因為（語氣較柔和）",
             "A softer, more polite から. After a noun or な-adjective it becomes なので."),
    "けど": ("contrast", "but", "但是 / 可是", "Casual 'but' at the end of the first clause. けれど / けれども / が are the same 'but' in more formal clothes."),
    "けれど": ("contrast", "but", "但是 / 可是", "The fuller form of けど; けれども is more formal still."),
    "が": ("contrast", "but (written / formal)", "但是（書面）",
           "が as 'but' is the written, formal one. It is not the subject marker here: the clause before it is a whole sentence."),
    "のに": ("contrast", "even though", "明明…卻 / 儘管",
             "Contrast with a feeling of disappointment or complaint: it did not turn out the way you expected."),
    "し": ("addition", "and what's more / and also", "而且 / 又…又…",
           "Lists reasons or points: A し B means 'A, and B too'. Plain form + し."),
    "と": ("condition", "when / if (natural result)", "一…就… / 如果",
           "Plain form + と: a result that always follows. Not a 'but'."),
    "たら": ("condition", "if / when (after it happens)", "如果…的話 / …之後",
             "Past form + ら. Works for 'if' and for 'once / when it has happened'. The everyday conditional."),
    "ば": ("condition", "if (general condition)", "如果 / 只要",
           "The え-sound of the verb + ば (安い becomes 安ければ). The textbook 'if', often a general rule or advice."),
    "ながら": ("simultaneous", "while (doing)", "一邊…一邊…",
               "ます-stem + ながら: two actions by the same person at once. The main action comes last."),
    "ても": ("concession", "even if / even though", "即使…也 / 就算…也",
             "て-form + も: whatever happens, the result is the same."),
}
# Only these are asked as "pick the blanked word": the rest change the verb itself (降っ+たら, 聞き+ながら), so a blank
# would show half a word. They are asked as Join questions instead.
_PICKABLE = {"から", "ので", "けど", "けれど", "が", "のに", "し"}
_CLASS_OF = {link: info[0] for link, info in PARTICLES.items()}
_RANKS = {"N5": 0, "N4": 1, "N3": 2, "N2": 3, "N1": 4, "any": 9}
# Wrong options allowed for each answer class (see the module docstring: nothing that could also be right).
_DISTRACTORS = {
    "reason": [("contrast", "けど"), ("condition", "と"), ("contrast", "のに")],
    "contrast": [("reason", "から"), ("addition", "し"), ("condition", "と")],
    "addition": [("contrast", "けど"), ("condition", "と"), ("contrast", "のに")],
}


def bank() -> list:
    global _bank
    if _bank is None:
        try:
            with open(_BANK_PATH, "r", encoding="utf-8") as f:
                _bank = json.load(f)
        except (OSError, ValueError):
            _bank = []
    return _bank


_GEMINI_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "connect_sentences", "gemini_sentences.json")
_gemini = None


def geminiBank() -> list:
    """Sentences Gemini wrote from the learner's own words (core/connect_gemini.py); [] until some have been made."""
    global _gemini
    if _gemini is None:
        try:
            with open(_GEMINI_PATH, "r", encoding="utf-8") as f:
                rows = json.load(f)
            _gemini = rows if isinstance(rows, list) else []
        except (OSError, ValueError):
            _gemini = []
    return _gemini


def reload() -> None:
    """Forget what was read, so sentences just written to disk are picked up."""
    global _gemini
    _gemini = None


def pool(maxLevel="N3", maxUnknown: int = 1, only=None) -> list:
    """The sentences a question can come from. Tatoeba ones are limited to `maxLevel`; Gemini ones are written from the learner's own
    words, so the level cap does not apply to them. `only="gemini"` leaves just those."""
    rank = _RANKS.get(maxLevel, 2)
    mine = list(geminiBank())
    if only == "gemini":
        return mine
    return [e for e in bank() if e["level"] <= rank and e["unknown"] <= maxUnknown] + mine


def _option(link: str, correct: bool) -> dict:
    _cls, en, zh, note = PARTICLES[link]
    return {"text": link, "correct": correct, "gloss": f"{en} · {zh}", "why": note}


# Words in the English that show which relation the particle carries. A pick question is only asked when the translation says so:
# Tatoeba's English is free ("お願いだから、席に戻って" -> "Please return to your seats") and a blank with no cue is a guess.
_CUES = {
    "reason": ("because", " so ", "since", "that's why", "therefore", "as i ", "as it "),
    "contrast": ("but", "although", "though", "however", "yet", "even if", "while", "still"),
    "addition": (" and ", "also", " too", "both", "as well", "not only", "moreover"),
    "concession": ("even", "no matter", "although", "though", "however", "but"),
}


def hasCue(entry: dict) -> bool:
    """True when the English shows the relation the particle carries. Particles with no cue list (たら, ば, ながら) need none:
    nothing else in the sentence can be mistaken for them."""
    link = entry["link"]
    cls = _CLASS_OF.get(link)
    if cls not in _CUES:
        return True
    english = " " + entry["en"].lower() + " "
    return any(cue in english for cue in _CUES[cls])


def _plain(entry: dict) -> bool:
    """True when `のに` can follow what is before the particle: not a noun / だ / です (those need な)."""
    return entry["prevText"] not in ("だ", "です", "ん") and not entry["prev"].startswith("名詞")


def _credit(entry: dict) -> str:
    if entry.get("source") == "gemini":
        word = f" from your word {entry['word']}" if entry.get("word") else ""
        return f"Written by Gemini{word}; the structure is checked, but it may sound slightly off"
    return f"Tatoeba #{entry['tatoeba']} (CC BY 2.0 FR)" if entry.get("tatoeba") else "Tatoeba"


def buildPick(entry: dict, rng=None):
    """A pick question for one bank entry, or None when fewer than three safe options exist."""
    rng = rng or random.Random()
    answer = entry["link"]
    cls = _CLASS_OF.get(answer)
    if answer not in _PICKABLE or cls not in _DISTRACTORS or not hasCue(entry):
        return None
    if entry.get("aPlain", entry["a"]) != entry["a"]:        # 静かな|ので: the part before the blank is not a clause on its own
        return None
    wrong = []
    for _c, link in _DISTRACTORS[cls]:
        if link == "のに" and not _plain(entry):
            continue
        if link not in wrong and link != answer and _CLASS_OF[link] != cls:
            wrong.append(link)
    # one per relation class: a second contrast word next to the first would only muddy the choice
    seen, picked = {cls}, []
    for link in wrong:
        if _CLASS_OF[link] not in seen:
            seen.add(_CLASS_OF[link])
            picked.append(link)
    if len(picked) < 2:
        return None
    options = [_option(answer, True)] + [_option(link, False) for link in picked]
    rng.shuffle(options)
    return {"type": "pick", "label": "Which word links the two parts?", "prompt": f"{entry['a']}　＿＿＿　{entry['b']}",
            "a": entry["a"], "b": entry["b"], "english": entry["en"], "choices": options,
            "answerIndex": next(i for i, o in enumerate(options) if o["correct"]),
            "note": _credit(entry), "key": ("gemini-pick:" if entry.get("source") == "gemini" else "corpus-pick:") + entry["ja"], "link": entry["link"]}


def buildJoin(entry: dict):
    """A join question for one bank entry. Only particles that attach to the clause as it stands (the answer is the original
    sentence, so it is right by construction)."""
    link = entry["link"]
    if link not in PARTICLES or link == "と":
        return None
    if link in ("のに", "ても") and not hasCue(entry):
        return None          # のに also means 'for the purpose of' (着くのに時間がかかる) and ても sits in set phrases: the English must show the contrast
    a = entry.get("aPlain", entry["a"]) + "。"
    return {"type": "join", "label": f"Join the two sentences with: {entry['link']}", "prompt": f"{a}\n{entry['b']}",
            "a": a, "b": entry["b"], "english": entry["en"], "accepted": [entry["ja"]], "answer": entry["ja"],
            "note": PARTICLES[entry["link"]][3] + "  ·  " + _credit(entry),
            "key": ("gemini-join:" if entry.get("source") == "gemini" else "corpus-join:") + entry["ja"], "link": entry["link"]}


def buildQuestion(kind: str, maxLevel="N3", rng=None, only=None, link=None):
    """One question of `kind` ("pick" | "join") from the bank, or None when the bank has nothing at this level.
    Drawn particle by particle, not sentence by sentence (the bank holds 800 たら but 58 し, and a plain draw would be all たら):
    a particle that was not asked lately comes first, then a sentence of it that was not asked lately. `link` asks for that
    particle only (a retry after a miss)."""
    rng = rng or random.Random()
    byLink = {}
    for entry in pool(maxLevel, only=only):
        byLink.setdefault(entry["link"], []).append(entry)
    if link:
        order = [link] if link in byLink else []
    else:
        recent = connect_quiz.recentLinks()
        order = sorted(byLink, key=lambda k: (k in recent, rng.random()))      # not-recent first, otherwise random
    seen = connect_quiz.recentKeys()
    for name in order:
        rows = byLink[name][:]
        rng.shuffle(rows)
        rows.sort(key=lambda e: (("gemini-" if e.get("source") == "gemini" else "corpus-") + kind + ":" + e["ja"]) in seen)   # unseen first
        for entry in rows[:40]:
            question = buildPick(entry, rng) if kind == "pick" else buildJoin(entry)
            if question:
                return question
    return None


def isCorrect(accepted, typed: str) -> bool:
    return connect_quiz.isCorrect(accepted, typed)
