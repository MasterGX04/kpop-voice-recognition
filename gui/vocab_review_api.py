"""
Api surface for the PyWebView vocab review screen (Milestone 1 of
.claude/FLASHCARD_WEB_UPGRADE_PLAN.md). Thin wrapper over core.vocab_store_ja/_ko/vocab_link - same
"no business logic of its own" posture as the old gui/vocab_review.py, just reachable over the JS
bridge instead of direct Python calls. Kept free of any `webview` import so it's unit-testable on
its own (see core/test_vocab_review_api.py) without needing a real window.

Every method returns {"ok": True, "data": ...} or {"ok": False, "error": str}. Never let an
exception cross the JS bridge silently (it would otherwise vanish into a browser-console line the
user never sees) - see FLASHCARD_WEB_UPGRADE_PLAN.md's "Error surfacing" note.
"""

import atexit
import random
import threading
import time
import traceback

import pygame

from core import vocab_store_ja, vocab_store_ko, vocab_link, gemini_client, translation_log, jlpt_levels
from core import distractors
from core.occurrence_pick import pickVariant, SCAN_LIMIT
from core.reading_quiz import buildReadingChoices
from core.word_quiz import buildQuestion
from core import grammar_quiz, grammar_starred, grammar_tally, katakana_drill, connect_quiz, connect_corpus, connect_gemini, furigana
from core import cloze
from core.cloze import buildClozeCard, buildClozeChoiceCard, orderOccurrencesForCloze
from core.group_registry import GroupRegistry
from core.karaoke_timing import timeLine, calibrateLag, rowCheck, nudgeAnchor
from core import tap_store, line_timing
from core import lyric_file
from core.lyric_text import dropColourBars, findRawLyricEntry, findRawLyricText, stripAll, toEditorText, fromEditorText
from core.song_stats import loadRawLabels
from core.srs_fsrs import formatInterval
from core.util_functions import (makeSlowClip, pickBestAudioForStem, ensureAudioForPlayback, chunkToMs, clipStartOffsetMs,
                                 WORD_LEAD_MS, CHUNK_DURATION_MS, KARAOKE_LATENCY_MS, TAP_LAG_MS, MIN_REACTION_MS)

# Higher than getOccurrences()'s own default of 5 - that default was tuned for "show a couple of
# example sentences" in the occurrence row, not for maximizing the odds a cloze card can be built
# from at least one of them (see getClozeCardDetail()).
_CLOZE_OCCURRENCE_LIMIT = 20

_STORES = {"Japanese": vocab_store_ja, "Korean": vocab_store_ko}
_LINK_LANGUAGE = {"Japanese": "ja", "Korean": "ko"}
_groupRegistry = GroupRegistry()


def _ok(data=None):
    return {"ok": True, "data": data}


def _err(exc):
    traceback.print_exc()
    return {"ok": False, "error": str(exc)}


def _hasNoMeaning(card):
    meaning = card.get("meaning") or {}
    return meaning.get("status") != "found"


def _songOccurrences(store, vocabId, limit, song):
    """Occurrences from the selected song first; falls back to any song when the word has none
    there (or no song is selected)."""
    if song:
        found = store.getOccurrences(vocabId, limit=limit, group=song["group"], song=song["song"])
        if found:
            return found
    return store.getOccurrences(vocabId, limit=limit)


def _lineTranslation(occurrence):
    """The English translation the author saved with this lyric (saved_labels/<group>/<song>_lyrics.json), or None. Lets the
    cloze show what the whole line means so the blank is not a blind guess."""
    try:
        entries, _ = lyric_file._load(lyric_file.lyricsPath(occurrence["group"], occurrence["song"]))
        entry = findRawLyricEntry(entries, occurrence.get("lyricId"), occurrence["lyricLine"])
        text = stripAll((entry or {}).get("english") or "").replace("\n", " ").strip()
        if text:
            return text
    except Exception:
        pass
    try:                                    # Tatoeba / own sentences keep their English in the DB (core/sentence_matcher.py)
        from core import sentence_matcher
        return sentence_matcher.getTranslation(occurrence.get("lyricId"))
    except Exception:
        return None


def _clozeRuby(card):
    """Furigana for everything a cloze card shows in Japanese: the (windowed) blanked line, each option, and the whole line with
    the answer filled in (shown after answering). The blank itself has no kana, so the answer is never given away."""
    try:
        blanked = card["blankedLine"]
        whole = furigana.rubySegments(blanked)           # readings are worked out on the whole line, then the window is cut out
        focus = card.get("focusLine") or blanked
        core = focus.strip("…")
        at = blanked.find(core)
        if focus == blanked or at < 0 or "".join(s["text"] for s in whole) != blanked:
            line = whole if focus == blanked else furigana.rubySegments(focus)
        else:
            line = furigana.sliceSegments(whole, at, at + len(core))
            if focus.startswith("…"):
                line.insert(0, {"text": "…", "ruby": None})
            if focus.endswith("…"):
                line.append({"text": "…", "ruby": None})
        card["ruby"] = {
            "line": line,
            "full": furigana.rubySegments(blanked.replace(cloze.BLANK_MARKER, card["answerSurface"])),
            "choices": [furigana.rubySegments(c["text"]) for c in card.get("choices") or []],
        }
    except Exception:
        traceback.print_exc()        # the card still works without kana
    return card


def _localChunks(text, language):
    """The local tagger's split of a line as head+tail chunks - the ground truth handed to Gemini."""
    if language == "Japanese":
        from core import grammar_breakdown
        return grammar_breakdown.groupIntoChunks(grammar_breakdown.breakdownLine(text))
    from core import korean_grammar_breakdown
    return korean_grammar_breakdown.groupIntoChunks(korean_grammar_breakdown.breakdownLine(text), text)


class VocabReviewApi:
    def __init__(self, startupRequest=None):
        self._startupRequest = startupRequest   # set when the Tk app opened this window for one lyric (tap along)
        # This process has no Tk/Toplevel driving pygame like gui/audio_tester.py's
        # VoiceDetectionApp does - init the mixer lazily on first playback request instead.
        self._mixerReady = False
        self._stopTimer = None
        # Whatever way this process ends, never leave a clip running (a clip is the whole song file with a stop timer).
        atexit.register(self.shutdown)
        # The multiple-choice cloze needs the distractor word pool (~3 s to build) and the tagger; build both off the
        # UI thread now so the first question doesn't stall.
        threading.Thread(target=self._warmQuizData, daemon=True).start()

    @staticmethod
    def _warmQuizData():
        try:
            distractors.warmUp()
            from core import grammar_breakdown
            grammar_breakdown.getTagger()
        except Exception:
            traceback.print_exc()

    def _ensureMixer(self):
        if not self._mixerReady:
            pygame.mixer.init()
            self._mixerReady = True

    def listSongs(self, language):
        """[{group, song, wordCount}] sorted Group -> Song, for the song picker."""
        try:
            return _ok(_STORES[language].listSongs())
        except Exception as exc:
            return _err(exc)

    def listQueue(self, language, track, showAll=False, missingMeaningOnly=False, ambiguousOnly=False,
                  song=None):
        """Mirrors gui/vocab_review.py's old loadQueue(): due cards (or every word, if showAll)
        filtered by missing-meaning / ambiguous-Hanja, same as today. `song` ({group, song}) lists
        that song's words in lyric order instead - all of them, since the point is lookup."""
        try:
            store = _STORES[language]
            if song:
                cards = store.listSongVocab(song["group"], song["song"])
            else:
                cards = store.listAllVocab() if showAll else store.getDueCards(track, limit=200)
            if missingMeaningOnly:
                cards = [c for c in cards if _hasNoMeaning(c)]
            if ambiguousOnly and language == "Korean":
                cards = [c for c in cards if len(c.get("hanjaCandidates") or []) >= 2]
            return _ok(cards)
        except Exception as exc:
            return _err(exc)

    def getNextCard(self, language, track, song=None, shuffleNew=False):
        """Study mode: the single next card from the FSRS queue (learning -> due reviews ->
        capped new cards), or None when the session is done. Called again after every rating, so
        an "Again" card can come back within the same session."""
        try:
            songKey = (song["group"], song["song"]) if song else None
            return _ok(_STORES[language].getNextCard(track, song=songKey, shuffleNew=shuffleNew))
        except Exception as exc:
            return _err(exc)

    def getCardDetail(self, vocabId, language, song=None):
        """Occurrence line + cross-language cognate cousins for one card - fetched only for the
        currently displayed card, not prefetched for the whole queue (mirrors _formatBody())."""
        try:
            store = _STORES[language]
            # Scans every occurrence so a line repeated by several singers can be re-rolled (core/occurrence_pick.py).
            occurrence = pickVariant(_songOccurrences(store, vocabId, SCAN_LIMIT, song))
            linked = vocab_link.getLinkedWords(_LINK_LANGUAGE[language], vocabId)
            return _ok({"occurrence": occurrence, "linked": linked})
        except Exception as exc:
            return _err(exc)

    def getKanjiInfo(self, language, lemma, lemmaReading=None):
        """JLPT level of the word plus, per kanji in it, its level and on/kun readings (.claude/
        JLPT_LEVEL_STRIP_PLAN.md, M2). Japanese only - a Korean card gets no kanji rows. `lemma` /
        `lemmaReading` are supplied by the caller (already held by the queue card), like
        getClozeCardDetail(), so no DB read is needed."""
        try:
            if language != "Japanese":
                return _ok({"jlptLevel": None, "kanji": []})
            return _ok(jlpt_levels.describeWord(lemma, lemmaReading))
        except Exception as exc:
            return _err(exc)

    def getReadingChoices(self, language, lemma, lemmaReading):
        """Kanji -> reading multiple choice for a Reading card (.claude/QUIZ_SUITE_PLAN.md, M3): {"choices": [{text,
        why, correct}], "answerIndex"}, or ok(None) when no good question exists for this word (no kanji, not
        Japanese, too few believable wrong readings) so the page shows the plain card instead. `lemma` and
        `lemmaReading` come from the queue card the page already holds, like getKanjiInfo()."""
        try:
            return _ok(buildReadingChoices(language, lemma, lemmaReading))
        except Exception as exc:
            return _err(exc)

    def getQuizQuestion(self, language, lemma, lemmaReading, gloss, katakanaChance=0.0):
        """One multiple-choice question for a Reading card (.claude/QUIZ_SUITE_PLAN.md, M3 + M4): randomly "reading"
        (pick the reading), "word" (kana + meaning -> pick the kanji word) or, for words on the false-friend list,
        "falseFriend" (pick the real Japanese meaning). Returns {type, label, prompt, choices, answerIndex}, or ok(None)
        when no good question exists so the page shows the plain card. `prompt` is the text to show in place of the
        word (None = keep showing the word). Everything comes from the queue card the page already holds."""
        try:
            question = buildQuestion(language, lemma, lemmaReading, gloss or [])
            # Now and then the readings are shown in katakana instead of hiragana, so katakana gets seen in a place
            # that already makes you read kana. Only "pick the reading" questions: that is the kanji-pronunciation quiz.
            if question and question.get("type") == "reading" and random.random() < float(katakanaChance or 0):
                question = katakana_drill.toKatakanaChoices(question)
            return _ok(question)
        except Exception as exc:
            return _err(exc)

    def getKatakanaQuestion(self, mode="mix"):
        """One typed-romaji katakana question (core/katakana_drill.py): {type "char"|"word", prompt (katakana), answer
        (romaji), lookalikes, note, lemma}. Words come from the learner's own vocabulary (readings, transliterated)."""
        try:
            words = [{"lemma": c["lemma"], "reading": c.get("lemmaReading") or ""}
                     for c in vocab_store_ja.listAllVocab(limit=100000)]
            return _ok(katakana_drill.buildQuestion(words, mode))
        except Exception as exc:
            return _err(exc)

    def checkKatakanaAnswer(self, expected, typed):
        """True when the typed romaji matches (loose about shi/si, tsu/tu and long vowels)."""
        try:
            return _ok(katakana_drill.isCorrect(expected, typed))
        except Exception as exc:
            return _err(exc)

    def getConnectQuestion(self, mode="mix", source="mix", maxLevel="N3", link=None):
        """One Connect question (core/connect_quiz.py): {type "pick"|"join", label, prompt, english, ...}. "pick" carries
        `choices` / `answerIndex`; "join" carries the `accepted` sentences for checkConnectAnswer. `source`: "mix" | "hand" |
        "corpus" (real Tatoeba sentences, core/connect_corpus.py); `maxLevel`: hardest JLPT level of a corpus sentence. `link`: a retry after a miss:
        a different sentence with the same particle / connector (the question's own `link` field)."""
        try:
            if source == "gemini" and not connect_corpus.geminiBank():
                return {"ok": False, "error": "No Gemini sentences yet. Press 'Write sentences from my words' first."}
            question = connect_quiz.buildQuestion(mode, source=source or "mix", maxLevel=maxLevel or "N3",
                                                    link=link or None)
            # Furigana for every Japanese string the page shows, so the toggle is instant (no round trip per click).
            parts = {"a": question["a"], "b": question["b"]}
            if question["type"] == "join":
                parts["answer"] = question["answer"]
            question["ruby"] = {key: furigana.rubySegments(text) for key, text in parts.items()}
            return _ok(question)
        except Exception as exc:
            return _err(exc)

    def makeConnectSentences(self):
        """Ask Gemini for fresh Connect sentences written from the learner's own not-yet-known words (core/connect_gemini.py).
        Only sentences the local tagger confirms are kept. Returns {added, rejected, total, byLink, links}."""
        try:
            result = connect_gemini.generate(vocab_store_ja.listAllVocab(limit=100000))
            connect_corpus.reload()
            return _ok(result)
        except gemini_client.GeminiError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def checkConnectAnswer(self, accepted, typed):
        """True when the typed joined sentence reads the same as an accepted one (kanji / kana / punctuation ignored)."""
        try:
            return _ok(connect_quiz.isCorrect(accepted or [], typed))
        except Exception as exc:
            return _err(exc)

    def checkReadingAnswer(self, expected, typed):
        """True when the typed reading (romaji, hiragana or katakana) equals the word's reading; the long-vowel mark
        and spaces are ignored (core/romaji.toHiraganaQuery normalises both sides)."""
        try:
            from core.romaji import toHiraganaQuery
            return _ok(bool(typed and typed.strip()) and toHiraganaQuery(expected) == toHiraganaQuery(typed))
        except Exception as exc:
            return _err(exc)

    def getGrammarQuestion(self, level=None, focus="favour"):
        """One Grammar ("Parse it") question about one of the learner's own verbs or i-adjectives (core/grammar_quiz.py,
        core/verb_chain.py). Japanese only. {type, label, prompt, choices, answerIndex, points, surface, lemma, breakdown,
        notes, formKey, starred}, or ok(None) when no word can be quizzed. `level` 1-3 caps how many helper endings the form
        has. `focus`: "favour" (starred forms more often), "only" (starred forms only), "off" (ignore stars)."""
        try:
            lemmas = [c["lemma"] for c in vocab_store_ja.listAllVocab(limit=100000)]
            return _ok(grammar_quiz.buildGrammarQuestion(lemmas, level=int(level) if level else None, focus=focus or "favour"))
        except Exception as exc:
            return _err(exc)

    def getStarredForms(self):
        """{starred: [{key, ops, terminal, label}], choices: {helpers, endings}} for the Grammar quiz's starred-forms list."""
        try:
            return _ok({"starred": grammar_starred.listStarred(), "choices": grammar_starred.formChoices()})
        except Exception as exc:
            return _err(exc)

    def setFormStarred(self, ops, terminal, starred):
        """Star / unstar a form (ops list + terminal key) so the Grammar quiz asks it more often."""
        try:
            grammar_starred.setStarred(list(ops or []), terminal, bool(starred))
            return _ok()
        except Exception as exc:
            return _err(exc)

    def gradeGrammarAnswer(self, lemma, ops, terminal, typed):
        """Grade the learner's TYPED form for a Grammar question (core/grammar_grade.py): {score 0-100, verdict, message,
        surface, typed, slips, matched, rightPoints, wrongPoints}. The tally counts points the typed form kept as right and
        the points it lost as wrong, so a form that is one ending off only dents that ending's accuracy."""
        try:
            result = grammar_quiz.gradeAnswer(lemma, ops, terminal, typed)
            if result["verdict"] != "empty":
                try:
                    grammar_tally.record(result["rightPoints"], True)
                    grammar_tally.record(result["wrongPoints"], False)
                except Exception:
                    traceback.print_exc()          # the grade still shows; only the tally missed it
            return _ok(result)
        except Exception as exc:
            return _err(exc)

    def explainGrammarForm(self, lemma, ops, terminal, cacheOnly=False):
        """Gemini's plain-English explanation (Traditional Chinese only on the example sentence) of the quizzed form (core.gemini_client.explainConjugation),
        built from the rule-made steps (味わう -> 味わわせる -> ...). `cacheOnly` returns a saved answer or None without a call."""
        try:
            steps = grammar_quiz.explanationSteps(lemma, ops, terminal)
            if not steps:
                return _ok(None)
            if cacheOnly:
                return _ok(gemini_client.cachedConjugation(lemma, steps[-1]["surface"]))
            return _ok(gemini_client.explainConjugation(lemma, grammar_quiz.glossFor(lemma), steps))
        except gemini_client.GeminiError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def recordGrammarAnswer(self, points, correct):
        """Count one Grammar answer against every grammar point it exercised (core/grammar_tally.py)."""
        try:
            grammar_tally.record(list(points or []), bool(correct))
            return _ok()
        except Exception as exc:
            return _err(exc)

    def getGrammarStats(self):
        """[{point, label, right, wrong, total, accuracy}] per grammar point, weakest first."""
        try:
            return _ok(grammar_tally.stats())
        except Exception as exc:
            return _err(exc)

    def getClozeCardDetail(self, vocabId, language, lemma, song=None, choice=False):
        """
        Grammar cloze drill (Milestone 5): blank `lemma`'s own surface span out of one of its real
        lyric-line occurrences. `lemma` is supplied by the caller (already held by the loaded queue
        card) rather than re-derived here - mirrors getCardDetail()'s own "queue already has
        lemma/surface, only occurrence/linked data is fetched per-card" design.

        Tries every real occurrence (up to _CLOZE_OCCURRENCE_LIMIT), shorter lines first - see
        core.cloze.orderOccurrencesForCloze()'s own docstring for why: a uniformly random line
        made this feel like "which song is this from" rather than "do you know this word",
        real user feedback. core.cloze.buildClozeCard() returns None when a given line's
        tokenization doesn't turn up a content entry matching this lemma (rare, e.g. a stale/
        edited lyric line) - falls through to the next candidate rather than giving up. Returns
        _ok(None) rather than an error when NO occurrence works - a real, expected "can't quiz this
        word right now" case, not a failure.

        `choice=True` (multiple-choice mode, .claude/QUIZ_SUITE_PLAN.md M2) returns the first occurrence that can
        produce a card with `choices` / `answerIndex`. When none can (kana-spelled variants, irregular verbs, too few
        believable wrong options) it falls back to the plain typed card, which simply has no `choices` key, so the page
        shows the typed cloze for that word instead of nothing.
        """
        try:
            store = _STORES[language]
            occurrences = _songOccurrences(store, vocabId, _CLOZE_OCCURRENCE_LIMIT, song)
            typed = None
            for occurrence in orderOccurrencesForCloze(occurrences):
                if choice:
                    card = buildClozeChoiceCard(language, lemma, occurrence["lyricLine"])
                    if card:
                        card["group"] = occurrence["group"]
                        card["song"] = occurrence["song"]
                        card["translation"] = _lineTranslation(occurrence)
                        return _ok(_clozeRuby(card))
                if typed is None or not choice:
                    card = buildClozeCard(language, lemma, occurrence["lyricLine"])
                    if card:
                        card["group"] = occurrence["group"]
                        card["song"] = occurrence["song"]
                        card["translation"] = _lineTranslation(occurrence)
                        if not choice:
                            return _ok(_clozeRuby(card) if language == "Japanese" else card)
                        typed = card
            return _ok(_clozeRuby(typed) if typed and language == "Japanese" else typed)
        except Exception as exc:
            return _err(exc)

    def getGrammarBreakdown(self, text, language):
        """
        Local (offline) grammar breakdown of one lyric line for the card's Grammar panel - a thin
        wrapper over core.grammar_breakdown / core.korean_grammar_breakdown, imported lazily so the
        tagger/Kiwi model only loads the first time the panel is actually opened.

        Returns {"language", "entries", "chunks"}: `entries` is the flat per-token list (both
        languages); `chunks` is the head+tail grouping per phrase (core.grammar_breakdown for Japanese, one
        chunk per space-separated word via core.korean_grammar_breakdown.groupIntoChunks for Korean).
        English has no breakdown, so it comes back empty rather than as an error.
        """
        try:
            if language == "Japanese":
                from core import grammar_breakdown
                entries = grammar_breakdown.breakdownLine(text)
                return _ok({"language": language, "entries": entries,
                            "chunks": grammar_breakdown.groupIntoChunks(entries)})
            if language == "Korean":
                from core import korean_grammar_breakdown
                entries = korean_grammar_breakdown.breakdownLine(text)
                return _ok({"language": language, "entries": entries,
                            "chunks": korean_grammar_breakdown.groupIntoChunks(entries, text)})
            return _ok({"language": language, "entries": [], "chunks": None})
        except Exception as exc:
            return _err(exc)

    def parseText(self, text, extraNames=None):
        """Add-text mode (.claude/TEXT_INTAKE_PLAN.md, M3): parse pasted Japanese reading material (a magazine sentence,
        a manga bubble) via core.text_intake.parseSentence. Returns {normalized, changes, warnings, chunks, words} where
        each word is {surface, lemma, reading, category, meaning, kind, status, count}: kind "word" | "name" | "proper" |
        "suffix", status "new" | "queued" | "learning" | "known". `names` lists the personal names / handles found (their tokens
        are not in `words`): {surface, reading, status "saved" | "guess", source, note, count}. `extraNames` ([{surface,
        reading, note}]) are names the learner typed in but has not saved yet: treated as saved for this parse only. Nothing is
        written."""
        try:
            from core import names, text_intake
            known = dict(names.loadNames())
            known.update({(n.get("surface") or "").strip(): {"reading": (n.get("reading") or "").strip(), "note": n.get("note") or ""}
                          for n in (extraNames or []) if (n.get("surface") or "").strip() and (n.get("reading") or "").strip()})
            parsed = text_intake.parseSentence(text or "", names=known)
            words = [{k: v for k, v in w.items() if k not in ("analysis", "cognate", "pinyin")} for w in parsed["words"]]
            return _ok({"normalized": parsed["normalized"], "changes": parsed["changes"],
                        "warnings": parsed["warnings"], "chunks": parsed["chunks"], "words": words,
                        "names": parsed["names"]})
        except Exception as exc:
            return _err(exc)

    def addText(self, text, source, skip=None, alreadyKnown=None, names=None):
        """Save a pasted sentence (core.text_store.addSentence): every ordinary word becomes a card (or gains this
        sentence as an occurrence if it has one), listed in `skip` -> created suspended, in `alreadyKnown` -> seeded
        known. `names` = [{surface, reading, note, card}] the learner confirmed: saved to the names list (and optionally given a
        reading-only card). Returns the addSentence summary."""
        try:
            from core import text_store
            return _ok(text_store.addSentence(text or "", source or "", skip=skip or (), alreadyKnown=alreadyKnown or (),
                                              names=names or ()))
        except Exception as exc:
            return _err(exc)

    def lookupName(self, surface, parts=None, taggerSplit=None):
        """Ranked readings for one written name (core.name_readings, JMnedict), for the Names rows of Add text. `surface` may be a full
        name: every surname | given cut is tried and returned best first, each with ranked candidate readings and the reasons
        ({available, options}; options may be empty). `parts` = [{surface, reading}] are the tagger's tokens, used as hints
        (UniDic agreeing with a reading is a small bonus, never trusted alone); `taggerSplit` is where it cut surname | given."""
        try:
            from core import name_readings
            hints = {p.get("surface"): p.get("reading") or "" for p in (parts or []) if p.get("surface")}
            return _ok({"available": name_readings.isAvailable(),
                        "options": name_readings.splits(surface or "", taggerSplit=taggerSplit, hints=hints)})
        except Exception as exc:
            return _err(exc)

    def searchNames(self, query):
        """The name lookup box. Romaji, hiragana or katakana ("myoui", "みょうい") -> {kind: "reading", hiragana, results: the written
        names read that way}; anything with kanji -> {kind: "written", options: the ranked readings / splits of that written name}."""
        try:
            from core import name_readings
            query = (query or "").strip()
            if any(0x4E00 <= ord(ch) <= 0x9FFF for ch in query):
                return _ok({"kind": "written", "available": name_readings.isAvailable(),
                            "options": name_readings.splits(query)})
            found = name_readings.searchByReading(query)
            return _ok({"kind": "reading", "available": name_readings.isAvailable(), **found})
        except Exception as exc:
            return _err(exc)

    def kanaFromRomaji(self, text):
        """Romaji -> hiragana for a typed reading ("myoui" -> "みょうい"); other characters pass through."""
        try:
            from core.romaji import romajiToHiragana
            return _ok(romajiToHiragana(text or ""))
        except Exception as exc:
            return _err(exc)

    def listNames(self):
        """The learner's saved names: [{surface, reading, note}], most recently changed first."""
        try:
            from core import names
            return _ok(names.listNames())
        except Exception as exc:
            return _err(exc)

    def saveName(self, surface, reading, note="", split=None):
        """Save or correct one name's reading (core.names.saveName); `split` = where it cuts surname | given name."""
        try:
            from core import names
            return _ok({"isNew": names.saveName(surface, reading, note, split=split)})
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def deleteName(self, surface):
        try:
            from core import names
            return _ok({"deleted": names.deleteName(surface)})
        except Exception as exc:
            return _err(exc)

    def levelLoad(self, level, apply=False):
        """JLPT level loader (core.level_loader): a card for every word of `level` ("N5".."N1") that has none. apply=False is a
        preview that writes nothing. Returns {level, total, added, existing, unresolved} with counts plus the `unresolved` words."""
        try:
            from core import level_loader
            r = level_loader.loadLevel(level, apply=bool(apply))
            return _ok({"level": r["level"], "total": r["total"], "added": len(r["added"]),
                        "existing": len(r["existing"]), "unresolved": r["unresolved"]})
        except Exception as exc:
            return _err(exc)

    def listLemmaOverrides(self):
        """The learner's "use kana" rules: [{lemma, kana}], newest first (core.lemma_overrides)."""
        try:
            from core import lemma_overrides
            return _ok(lemma_overrides.listOverrides())
        except Exception as exc:
            return _err(exc)

    def lemmaOptions(self, lemma, reading):
        """The "spelling..." picker of Add text: every way to write `reading` (the word's dictionary reading in hiragana), kana first,
        each with its own meaning - [{lemma, gloss, kana, everyday, current}] (core.expressions.spellingOptions). `lemma` marks the
        current one."""
        try:
            from core import expressions
            return _ok(expressions.spellingOptions(reading or "", current=lemma))
        except Exception as exc:
            return _err(exc)

    def saveLemmaOverride(self, lemma, kana):
        """Replace the lemma the tagger produced (とうとう -> 蕩々, つき -> 突き) by `kana`: the kana word ("use kana") or another
        spelling picked from lemmaOptions. Applies only to text typed in kana, and only to that exact lemma."""
        try:
            from core import lemma_overrides
            return _ok({"isNew": lemma_overrides.saveOverride(lemma, kana)})
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def deleteLemmaOverride(self, lemma):
        try:
            from core import lemma_overrides
            return _ok({"deleted": lemma_overrides.deleteOverride(lemma)})
        except Exception as exc:
            return _err(exc)

    @staticmethod
    def _textKey(text, source):
        """(normalized text, source, lyricId) exactly as addText stores a sentence, so attempts graded here line up with the
        saved occurrence (same group "Reading", same source, same line text)."""
        from core import text_intake, text_store
        normalized = text_intake.normalizeText(text or "")[0]
        return normalized, (source or "").strip() or text_store.DEFAULT_SOURCE, text_store.sentenceId(normalized)

    def gradeText(self, text, answer, source=""):
        """Translation quiz for pasted reading material (.claude/TEXT_INTAKE_PLAN.md, M4): the same Gemini grader and
        translation_attempt log as a lyric line, filed under group "Reading" with `source` as the "song". Works whether or not
        the sentence has been saved as cards. Returns gradeTranslation's result."""
        try:
            normalized, source, lyricId = self._textKey(text, source)
            return self.gradeTranslation(normalized, "Japanese", answer, vocab_store_ja.READING_GROUP, source, [], lyricId)
        except Exception as exc:
            return _err(exc)

    def getTextTranslationHistory(self, text, source=""):
        """Earlier translation attempts at this pasted text under this source: {history, summary}."""
        try:
            normalized, source, _ = self._textKey(text, source)
            return self.getTranslationHistory(normalized, "Japanese", vocab_store_ja.READING_GROUP, source)
        except Exception as exc:
            return _err(exc)

    def explainGrammar(self, text, language, cacheOnly=False):
        """
        Gemini's explanation of one lyric line (core.gemini_client.explainLine), anchored to the same
        local split getGrammarBreakdown() shows. `cacheOnly` returns a previously saved answer or None
        without touching the network, so the panel can show earlier explanations for free. A GeminiError
        (no key, rate limit, ...) is a normal, readable message - returned as an error without a traceback.
        """
        try:
            if language not in ("Japanese", "Korean"):
                return _ok(None)
            if cacheOnly:
                return _ok(gemini_client.cachedExplanation(text, language))
            return _ok(gemini_client.explainLine(text, language, _localChunks(text, language)))
        except gemini_client.GeminiError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def canQuizTranslation(self, text, language):
        """Whether the translation quiz makes sense for this line: Japanese/Korean lines with at least one
        kana/kanji/hangul character. A line that is already all English has nothing to translate."""
        try:
            return _ok(language in ("Japanese", "Korean") and not gemini_client.isEntirelyEnglish(text or ""))
        except Exception as exc:
            return _err(exc)

    def gradeTranslation(self, text, language, answer, group=None, song=None, singers=None, lyricId=None):
        """
        Translation quiz: Gemini grades the learner's own English translation of one lyric line out of 10
        (one decimal) with feedback, a reference translation, and what was right/missed. English already
        inside the line (e.g. "Unpuzzle my lego") is passed to the grader as given, not something to
        translate. `group`/`song`/`singers` give the grader the song's context so it can accept any
        plausible pronoun and reading. Not cached - every attempt differs. Gemini problems come back as
        readable messages.

        Every graded attempt is saved to the translation_attempt table (core/translation_log.py) so progress
        can be read back. The result carries `saved` (False if the write failed - the grade is still
        shown, never lost to a database problem), plus the line's updated `history` and `summary`.
        """
        try:
            if language not in ("Japanese", "Korean"):
                return {"ok": False, "error": "The translation quiz is for Japanese and Korean lines."}
            if not (answer or "").strip():
                return {"ok": False, "error": "Type your translation first."}
            context = {"group": group, "song": song, "singers": singers or []}
            result = gemini_client.gradeTranslation(text, language, answer, _localChunks(text, language),
                                                    context=context)
            try:
                translation_log.recordAttempt(language, group, song, lyricId, text, answer.strip(), result,
                                              model=gemini_client.modelName())
                result["saved"] = True
            except Exception:
                traceback.print_exc()
                result["saved"] = False
            history = translation_log.getLineHistory(language, group, song, text) if result["saved"] else []
            result["history"] = history
            result["summary"] = translation_log.summarize(history)
            return _ok(result)
        except gemini_client.GeminiError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def getTranslationHistory(self, text, language, group=None, song=None):
        """Every earlier attempt at this exact line (oldest first) plus {attempts, first, last, best}."""
        try:
            history = translation_log.getLineHistory(language, group, song, text)
            return _ok({"history": history, "summary": translation_log.summarize(history)})
        except Exception as exc:
            return _err(exc)

    def getTranslationProgress(self, language=None):
        """Overall translation-quiz progress: lines tried, attempts, first-vs-latest averages, and one row
        per line ever attempted (most recent first)."""
        try:
            return _ok(translation_log.getProgress(language))
        except Exception as exc:
            return _err(exc)

    def getCognateBridge(self, vocabId, language):
        """JA/KO/Chinese-source three-way comparison (Milestone 3) - see
        core.vocab_link.getCognateBridge for the full shape/degrade-gracefully rules."""
        try:
            return _ok(vocab_link.getCognateBridge(_LINK_LANGUAGE[language], vocabId))
        except Exception as exc:
            return _err(exc)

    def previewIntervals(self, vocabId, language, track):
        """Seconds until due for each of again/hard/good/easy, plus ready-made button labels
        ("10m", "8d") - current card only, like getCardDetail()."""
        try:
            seconds = _STORES[language].previewIntervals(vocabId, track)
            if seconds is None:
                raise KeyError(f"no SRS card for word {vocabId}")
            labels = {name: formatInterval(s) for name, s in seconds.items()}
            return _ok({"seconds": seconds, "labels": labels})
        except Exception as exc:
            return _err(exc)

    def rate(self, vocabId, language, track, rating):
        try:
            _STORES[language].submitReview(vocabId, track, rating)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def updateMeaning(self, vocabId, language, glossList, pos=None):
        try:
            _STORES[language].updateMeaning(vocabId, glossList, pos)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def updateSurface(self, vocabId, language, surface):
        """Japanese-only: hand-set the displayed spelling (blank resets it)."""
        try:
            if language != "Japanese":
                raise ValueError("Editing the spelling is only supported for Japanese words")
            vocab_store_ja.updateSurface(vocabId, surface)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def deleteWord(self, vocabId, language):
        try:
            _STORES[language].deleteVocab(vocabId)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def keepOnlyHanja(self, vocabId, hanjaId):
        """Korean-only. No return payload - the caller already has the full candidate list
        client-side and just filters it down to the kept one, same as the old Tkinter screen did."""
        try:
            vocab_store_ko.keepOnlyHanjaCandidate(vocabId, hanjaId)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def clearHanja(self, vocabId):
        """Korean-only."""
        try:
            vocab_store_ko.clearHanjaCandidates(vocabId)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def setSuspended(self, vocabIds, language, suspended):
        try:
            _STORES[language].setSuspended(vocabIds, bool(suspended))
            return _ok()
        except Exception as exc:
            return _err(exc)

    def markKnown(self, vocabIds, language):
        try:
            _STORES[language].markKnown(vocabIds)
            return _ok()
        except Exception as exc:
            return _err(exc)

    def listTriageCandidates(self, language, limit=100):
        """Untouched words, most frequent in your lyrics first - for the bulk known/suspend screen."""
        try:
            return _ok(_STORES[language].listTriageCandidates(limit))
        except Exception as exc:
            return _err(exc)

    def speakSentence(self, text, slow=False):
        """Reads an example sentence aloud (a line with no song clip) with a neural voice (core.sentence_audio). The clip is made the
        first time (needs internet, ~1-2 s) and kept on disk, so later plays are instant and offline. Returns {"cached": whether it
        was already on disk}; if the clip cannot be made the error says why (offline, service refused)."""
        try:
            from core import sentence_audio
            speed = "slow" if slow else "normal"
            wasCached = sentence_audio.isCached(text, speed)
            path = sentence_audio.ensureAudio(text, speed)
            if self._stopTimer is not None:
                self._stopTimer.cancel()
                self._stopTimer = None
            self._ensureMixer()
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            return _ok({"cached": wasCached})
        except Exception as exc:
            return _err(exc)

    def prefetchSentenceAudio(self, text):
        """Makes the normal-speed clip for a sentence in the background-friendly way (no playback), so its Speak button is instant.
        Never an error for the page: offline just means it is made on the first click instead."""
        try:
            from core import sentence_audio
            sentence_audio.ensureAudio(text, "normal")
            return _ok(True)
        except Exception:
            return _ok(False)

    def stopAudio(self):
        """Stops any occurrence clip currently playing (called when the flashcard changes)."""
        try:
            if self._stopTimer is not None:
                self._stopTimer.cancel()
                self._stopTimer = None
            if self._mixerReady:
                pygame.mixer.music.stop()
            return _ok()
        except Exception as exc:
            return _err(exc)

    def getStartupRequest(self):
        """The one-lyric tap-along request this window was opened with ({"language", "occurrence": {group, song,
        startChunk, endChunk, lyricLine, singers, lyricId}}), or None for the normal flashcard window."""
        return _ok(self._startupRequest)

    def closeWindow(self):
        """Close this window (the tap-only window closes itself when its dialog does)."""
        try:
            import webview
            for window in list(webview.windows):
                window.destroy()
            return _ok(None)
        except Exception as exc:
            return _err(exc)

    def shutdown(self):
        """Stops any clip and releases the mixer. Called when the review window closes: this runs in
        its own process (see gui/vocab_review_launcher.py), and without it a clip keeps playing
        until the process finally exits."""
        try:
            self.stopAudio()
            if self._mixerReady:
                pygame.mixer.quit()
                self._mixerReady = False
            return _ok()
        except Exception as exc:
            return _err(exc)

    def playOccurrenceAudio(self, group, song, startChunk, endChunk, startFraction=0, exact=False, rate=1.0):
        """Plays the song audio for one occurrence's [startChunk, endChunk) window - the flashcard
        audio-clip prompt (Milestone 2). Reuses the same file-resolution/caching path
        gui/voice_recognition_gui.py's selectSong() uses (getGroupMediaDir + pickBestAudioForStem +
        ensureAudioForPlayback), against this process's own independent pygame.mixer so it can't
        steal/interrupt Audio Tester's playback (see the plan's "separate process" architecture
        decision).

        `startFraction` (0..1, default 0 = whole clip): begin partway through the clip, for "play
        from this word" - the front end estimates a word's onset as a fraction of the line (see
        gui/web/vocab_review/karaoke.js), and core.util_functions.clipStartOffsetMs turns that into
        a safe offset (small lead-in, never leaving less than a short tail).

        `rate` < 1 plays a pitch-preserving slowed-down copy (core.util_functions.makeSlowClip) for the tap tool: the
        clip is cut from the decoded audio and played from its own start, so no MP3 seeking is involved. The page
        clock then advances `rate` song-seconds per real second (see the returned `rate`)."""
        try:
            songDir = _groupRegistry.getGroupMediaDir(group)
            audioPath = pickBestAudioForStem(songDir, song)
            if not audioPath:
                raise FileNotFoundError(f"No audio file found for {group}/{song}")

            cachedPath, _ = ensureAudioForPlayback(audioPath)

            # Cancel any previous clip's pending stop-timer first - otherwise a stop scheduled for
            # the last-played clip can fire after this one starts and cut it off early.
            if self._stopTimer is not None:
                self._stopTimer.cancel()

            self._ensureMixer()
            clipMs = max(0, chunkToMs(endChunk) - chunkToMs(startChunk))
            # exact=True: `startFraction` is already a lead-adjusted start (core.karaoke_timing playFraction)
            offsetMs = clipStartOffsetMs(clipMs, startFraction, 0 if exact else WORD_LEAD_MS)
            startSec = (chunkToMs(startChunk) + offsetMs) / 1000
            durationSec = (clipMs - offsetMs) / 1000

            rate = float(rate or 1.0)
            try:
                if rate < 1.0:
                    pygame.mixer.music.load(makeSlowClip(cachedPath, startSec, durationSec, rate))
                    pygame.mixer.music.play()
                    durationSec = durationSec / rate
                else:
                    rate = 1.0
                    pygame.mixer.music.load(cachedPath)
                    pygame.mixer.music.play(start=startSec)

                startedAtMs = time.time() * 1000           # the moment play() returned: audio is running from here
                timer = threading.Timer(durationSec, pygame.mixer.music.stop)
                timer.daemon = True
                timer.start()                              # can raise (e.g. while the interpreter is shutting down)
                self._stopTimer = timer
            except Exception:
                # The player runs the WHOLE song file; only this timer ends the clip. No timer -> no playback, never a song that
                # plays on to its end.
                try:
                    pygame.mixer.music.stop()
                except Exception:
                    pass
                raise
            # What the page needs to run its own karaoke clock (the audio lives in this process, JS cannot read
            # its position): the clip's absolute start chunk, how far into the clip playback actually began, and
            # the clip length. chunk now = clipStartChunk + (offsetMs + (elapsed ms - latencyMs) * rate) / CHUNK_MS.
            return _ok({"clipStartChunk": startChunk, "offsetMs": offsetMs, "clipMs": clipMs, "rate": rate,
                        "playMs": (clipMs - offsetMs) / rate, "chunkMs": CHUNK_DURATION_MS,
                        "latencyMs": KARAOKE_LATENCY_MS, "startedAtMs": startedAtMs})
        except Exception as exc:
            return _err(exc)

    def prepareSlowClip(self, group, song, startChunk, endChunk, rate):
        """Builds (and caches) the slowed-down copy of a whole occurrence clip ahead of time, so the tap tool's
        count-in is not followed by a pause while ffmpeg runs. No-op for rate 1."""
        try:
            if float(rate or 1.0) < 1.0:
                audioPath = pickBestAudioForStem(_groupRegistry.getGroupMediaDir(group), song)
                if not audioPath:
                    raise FileNotFoundError(f"No audio file found for {group}/{song}")
                cachedPath, _ = ensureAudioForPlayback(audioPath)
                clipMs = max(0, chunkToMs(endChunk) - chunkToMs(startChunk))
                makeSlowClip(cachedPath, chunkToMs(startChunk) / 1000, clipMs / 1000, float(rate))
            return _ok()
        except Exception as exc:
            return _err(exc)

    def getPlaybackPositionMs(self):
        """How long the current clip has been playing, in ms (pygame's own clock, not counting the seek offset), or
        None when nothing is playing. The page polls this now and then to correct drift in its own clock."""
        try:
            if not self._mixerReady or not pygame.mixer.music.get_busy():
                return _ok(None)
            pos = pygame.mixer.music.get_pos()
            return _ok(None if pos < 0 else pos)
        except Exception as exc:
            return _err(exc)

    def getMemberColor(self, group, singers):
        """Colour (groups.json: group name -> members -> color) of the card's first singer, or None. Only the first
        singer for now; duets/backing/ad-libs are not handled yet."""
        try:
            first = (singers or [None])[0]
            for member in (_groupRegistry.groups.get(group) or {}).get("members", []):
                if member.get("name") == first and member.get("color"):
                    return _ok(member["color"])
            return _ok(None)
        except Exception as exc:
            return _err(exc)

    def getMemberColors(self, group, singers):
        """Colour (or None) for each name in `singers`, in order - one per voice of a "||" parallel-voice line."""
        try:
            members = (_groupRegistry.groups.get(group) or {}).get("members", [])
            byName = {m.get("name"): m.get("color") for m in members if m.get("color")}
            return _ok([byName.get(name) for name in (singers or [])])
        except Exception as exc:
            return _err(exc)

    def setCompressedWord(self, text, on):
        """The tap dialog's squeeze button: list `text` (on) in data/compressed_words.txt, or drop every listed ending
        it matches (off). See core.compressed_words. Returns the words removed when turning off."""
        try:
            from core import compressed_words
            if on:
                compressed_words.addWord(text)
                return _ok([])
            return _ok(compressed_words.removeMatching(text))
        except Exception as exc:
            return _err(exc)

    def getKanjiReading(self, text):
        """Hiragana reading of a (kanji) word, for the pause editor's "split kanji" button. None if it has no
        kana reading or is not Japanese script."""
        try:
            from core.japanese_utils import kanjiLineToReading
            reading = kanjiLineToReading(stripAll(text), "hiragana").replace(" ", "")
            return _ok(reading or None)
        except Exception as exc:
            return _err(exc)

    # Timing glue lives in core.line_timing so the Tk LyricBox shares it.
    _timingText = staticmethod(line_timing.timingText)
    _tapKey = staticmethod(line_timing.tapKey)
    _timed = staticmethod(line_timing.timed)

    def getLineTiming(self, group, song, startChunk, endChunk, lyricLine, singers, language, lyricId=None, unit=None):
        """Word-by-word position estimates for one occurrence's lyric card, so the front end can
        make each word clickable ("play from here") at a sensible spot. Splits the line at the
        pauses marked in the song's label rows and weights words by their reading - see
        core.karaoke_timing. Returns {"stretches": n, "pieces": [...]}; pieces reassemble to the
        lyric text (with the Tk-only "|" colour markers and the invisible pause marker removed) and
        each word has a `fraction` (0..1 of the way through [startChunk, endChunk)). Returns None
        when there is no span.

        The stored occurrence line is clean, so the author's pause markers (core.lyric_text) are
        recovered from the song's lyrics file: by `lyricId` when the occurrence has one, else by
        matching the clean text. No match just means timing without markers.

        A saved tap-along take (core.tap_store) is applied automatically, so the highlight and click-to-play both
        use it at once. `unit` ("word" | "syllable") asks for one tap unit's view (the tap dialog); None picks the
        best saved take. Extra keys: `tapStatus` ("none" | "ok" | "stale": taps exist but the words changed since),
        `tapLag` (chunks removed from the taps), `tapUnit`, `lyricId` (resolved), plus the timeLine `words` /
        `rowStarts` / `pace`."""
        try:
            if startChunk is None or endChunk is None or endChunk <= startChunk:
                return _ok(None)
            timingText, resolvedId = self._timingText(group, song, lyricLine, lyricId)
            return _ok(self._timed(group, song, startChunk, endChunk, timingText, resolvedId,
                                   loadRawLabels(group, song), singers, language, unit))
        except Exception as exc:
            return _err(exc)

    def _prepareTaps(self, group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, taps, unit, rate):
        """Shared by saveTaps / previewTaps: the base (estimate-only) timing for `unit`, the taps with the human lag
        removed, and the lag itself. See saveTaps for the lag rules."""
        if startChunk is None or endChunk is None or endChunk <= startChunk:
            raise ValueError("This card has no audio span to tap along to.")
        timingText, resolvedId = self._timingText(group, song, lyricLine, lyricId)
        rows = loadRawLabels(group, song)
        base = timeLine(timingText, language, startChunk, endChunk, rows, singers, unit=unit)
        raw = {int(i): float(chunk) for i, chunk in (taps or {}).items() if 0 <= int(i) < len(base["words"])}
        lag, spread = calibrateLag(raw, base["rowStarts"], base["stretchStarts"],
                                   minLag=MIN_REACTION_MS * float(rate or 1.0) / CHUNK_DURATION_MS)
        measured = lag is not None
        if not measured:
            lag = TAP_LAG_MS * float(rate or 1.0) / CHUNK_DURATION_MS
        corrected = {i: max(float(startChunk), chunk - lag) for i, chunk in raw.items()}
        anchors = corrected
        return {"text": timingText, "id": resolvedId, "rows": rows, "base": base, "corrected": corrected, "anchors": anchors, "raw": raw,
                "lag": lag, "spread": spread, "measured": measured}

    def saveTaps(self, group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, taps,
                 unit="word", rate=1.0):
        """Save one tap-along take. `taps` is {unitIndex: chunk} exactly as the page clock read it (index = position
        in getLineTiming's `words` for that `unit`). The human lag is measured here from the taps on exact
        row-start units (core.karaoke_timing.calibrateLag; when fewer than two, TAP_LAG_MS in real time, which is
        TAP_LAG_MS * `rate` of song time on a slowed clip) and removed from every tap before saving, so the file holds
        corrected chunks. An empty `taps` clears that unit's take.
        Returns {lag, spread, measured, timing}: `timing` is the card re-timed with the saved take."""
        try:
            t = self._prepareTaps(group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, taps,
                                  unit, rate)
            tap_store.saveTake(group, song, self._tapKey(t["id"], unit), t["base"]["words"], t["anchors"],
                               lag=round(t["lag"], 2), raw=t["raw"], rate=float(rate or 1.0))
            timing = self._timed(group, song, startChunk, endChunk, t["text"], t["id"], t["rows"], singers, language, unit)
            return _ok({"lag": round(t["lag"], 2), "spread": t["spread"], "measured": t["measured"], "timing": timing,
                        "rowCheck": rowCheck(t["corrected"], t["base"]["stretchStarts"])})
        except tap_store.TapStoreError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def previewTaps(self, group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, taps,
                    unit="word", rate=1.0):
        """What a take WOULD do, without saving it (the tap dialog's replay): {lag, spread, measured, timing,
        estimate}: `timing` is the card timed with these taps (lag removed), `estimate` the same card with no taps,
        so the page can show how far each tapped unit moved."""
        try:
            t = self._prepareTaps(group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, taps,
                                  unit, rate)
            timing = timeLine(t["text"], language, startChunk, endChunk, t["rows"], singers,
                              anchors=t["anchors"], unit=unit)
            return _ok({"lag": round(t["lag"], 2), "spread": t["spread"], "measured": t["measured"],
                        "timing": timing, "estimate": t["base"], "anchors": t["anchors"],
                        "rowCheck": rowCheck(t["corrected"], t["base"]["stretchStarts"])})
        except Exception as exc:
            return _err(exc)

    def nudgeTake(self, group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, anchors, unit,
                  index, deltaChunks):
        """Fine-tune pass: move beat `index` of a take by `deltaChunks` (None = back to the estimate) and re-time the
        card. `anchors` are the take's CURRENT lag-corrected chunks ({unitIndex: chunk}); nothing is saved and no lag
        is subtracted. Returns {status, anchors, timing, beatStart}: status per core.karaoke_timing.nudgeAnchor
        ("moved" | "reset" | "edge" | "locked"), `anchors` the new set, `timing` the card timed with them."""
        try:
            if startChunk is None or endChunk is None or endChunk <= startChunk:
                raise ValueError("This card has no audio span to tap along to.")
            text, _ = self._timingText(group, song, lyricLine, lyricId)
            rows = loadRawLabels(group, song)
            current = {int(i): float(chunk) for i, chunk in (anchors or {}).items()}
            timing = timeLine(text, language, startChunk, endChunk, rows, singers, anchors=current, unit=unit)
            moved, status = nudgeAnchor(timing, current, int(index), deltaChunks)
            if status in ("moved", "reset"):
                timing = timeLine(text, language, startChunk, endChunk, rows, singers, anchors=moved, unit=unit)
            return _ok({"status": status, "anchors": moved, "timing": timing,
                        "beatStart": timing["slots"][int(index)]["startChunk"]})
        except Exception as exc:
            return _err(exc)

    def saveCorrectedTake(self, group, song, startChunk, endChunk, lyricLine, singers, language, lyricId, anchors,
                          unit="word", rate=None, raw=None, lag=None):
        """Save a take whose chunks are ALREADY corrected (a fine-tuned take): written as given, no lag measured or
        removed - saveTaps would subtract it a second time. `raw` / `rate` / `lag` (the uncorrected taps this take
        came from, their playback speed, the lag that was removed) are kept beside it; None keeps what the lyric's
        saved take already has. Returns {timing}."""
        try:
            if startChunk is None or endChunk is None or endChunk <= startChunk:
                raise ValueError("This card has no audio span to tap along to.")
            text, resolvedId = self._timingText(group, song, lyricLine, lyricId)
            rows = loadRawLabels(group, song)
            base = timeLine(text, language, startChunk, endChunk, rows, singers, unit=unit)
            count = len(base["words"])
            corrected = {int(i): float(chunk) for i, chunk in (anchors or {}).items() if 0 <= int(i) < count}
            key = self._tapKey(resolvedId, unit)
            old = tap_store.getTake(group, song, key, base["words"])
            if raw is None:
                raw = old["raw"]
            else:
                raw = {int(i): float(chunk) for i, chunk in raw.items() if 0 <= int(i) < count}
            if lag is None and old["status"] == "ok":
                lag = old["lag"]
            if rate is None and old["status"] == "ok":
                rate = old["rate"]
            tap_store.saveTake(group, song, key, base["words"], corrected, lag=lag, raw=raw,
                               rate=None if rate is None else float(rate))
            return _ok({"timing": self._timed(group, song, startChunk, endChunk, text, resolvedId, rows, singers,
                                              language, unit)})
        except tap_store.TapStoreError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)

    def previewPauseEdit(self, group, song, startChunk, endChunk, singers, language, editorText):
        """Live preview for the pause editor: for the text AS EDITED (not saved), which words land in which of the
        card's label rows. Lets the author see a wrong guess (a word in the wrong row, an empty row) and add a
        marker where the singer pauses, instead of saving and listening. Returns None when there is no span."""
        try:
            if startChunk is None or endChunk is None or endChunk <= startChunk:
                return _ok(None)
            text = dropColourBars(fromEditorText(editorText))
            result = timeLine(text, language, startChunk, endChunk, loadRawLabels(group, song), singers)
            rows = [{"start": a, "end": b, "seconds": round((b - a) * CHUNK_DURATION_MS / 1000, 1), "words": " ".join(words)}
                    for a, b, words in result["rows"]]
            return _ok({"rows": rows, "markers": result["markers"], "rowCount": result["stretches"]})
        except Exception as exc:
            return _err(exc)

    def getLyricForPauseEdit(self, group, song, lyricId, lyricLine):
        """The lyric text an occurrence came from, as the pause editor shows it (pause markers made visible as
        the editor stand-in), read from that song's own lyrics file - works for any song, not just the one
        the Tk app has open. See core.lyric_file for why this does not go through the Tk Lyric Editor."""
        try:
            resolvedId, raw = lyric_file.getRawLyric(group, song, lyricId, stripAll(lyricLine))
            return _ok({"lyricId": resolvedId, "text": toEditorText(raw)})
        except lyric_file.LyricEditError as exc:
            return {"ok": False, "error": str(exc)}      # a message for the user, not a bug: no traceback
        except Exception as exc:
            return _err(exc)

    def savePauseMarkers(self, group, song, lyricId, lyricLine, editorText):
        """Writes the edited text's pause markers into the song's lyrics file. Only markers may change (the
        wording is refused - see core.lyric_file). Takes the editor form (stand-in glyph) and returns it back."""
        try:
            written = lyric_file.setPauseMarkers(group, song, lyricId, stripAll(lyricLine), fromEditorText(editorText))
            return _ok({"text": toEditorText(written)})
        except lyric_file.LyricEditError as exc:
            return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return _err(exc)
