# JLPT level badge + paired kun/on kanji strip on flashcards

Status: M1-M3 built 2026-10-16, awaiting a visual check in the live window; M4 not started (see log at the bottom). Purpose: personal practice (N2 goal, see
`.claude/N2_STUDY_PLAN.md`), so no public-release concerns, but the data licences are kept in `data/jlpt/NOTICE.md`.

## Why

The user ranks words by "cost to me", not JLPT level (on'yomi compounds with a Mandarin cousin are cheap, kun'yomi
verbs are expensive). A level badge plus every kanji's kun/on readings on the card makes that triage quick, and
the song line the word came from is the memory hook (e.g. 強 -> "強がってみても 隠せないから Oh baby", TWICE - Better).

## Facts checked

- Per-kanji on/kun/pinyin already exist: `data/kanjidic2/readings.json` (12,759 kanji), loaded by
  `core/kanji_reference.py::_loadKanjiReadings`. Kun readings use "." for the okurigana boundary (つよ.い).
- The JLPT level is the only thing missing. Source: OpenJLPT 0.1.0 (CC BY-SA 4.0), which takes N5-N1 levels from
  Jonathan Waller's tanos.co.uk lists (CC BY). These are unofficial; KANJIDIC2's own jlpt field is the pre-2010
  4-level system and is NOT used.
- Match rate against the user's cards (2026-10-16): 76% of 551 Japanese cards found a vocab level. Unmatched are mostly
  literary/odd spellings (迷路, 綴る, 想い, 脳裏), so "no level" must display as "not on a JLPT list", not as an error.

## Milestones

- **M1 - data + lookup (core only).** `data/jlpt/` (NOTICE.md, build_levels.py, levels.json) and
  `core/jlpt_levels.py` with `getVocabLevel(lemma, reading)` and `getKanjiLevel(ch)`; tests in
  `core/test_jlpt_levels.py`. Done when the tests pass and 強/脳/隠 return N4/N2/N1.
- **M2 - API.** `VocabReviewApi.getCardDetail` also returns `jlptLevel` (word) and `kanji`: one row per kanji of the
  lemma with `char`, `level`, `on`, `kun`. Done when `core/test_vocab_review_api.py` covers it.
- **M3 - UI.** A level badge beside the word and a kanji strip under the occurrence row; the occurrence line is the hook.
  Verified by hand on 5 cards (UI only, no logic in JS beyond rendering).
- **M4 (optional).** Browse/Triage filter by level, and a "cost" tag (on'yomi with cognate vs kun'yomi verb).

## Log

- 2026-10-16 (M4a, variant spellings): `getVocabLevel` now keeps the EASIER of lemma/reading (何処 showed N1 but どこ is N5) and
  consults two explicit tables in `core/jlpt_levels.py`: `_VARIANT_CHARS` (old-form characters 樣殘隨遲竝繫觸) and
  `_VARIANT_WORDS` (想う, 出逢う, 失くす, 隣り, 計れる, 町角). Hand-picked on purpose; a test checks every target exists on a list.
  Match rate 420 -> 431 of 551 (78.2%). Not mapped because their standard form is not in the dataset either: 想い/思い,
  頑張る, 迷う, 抱き締める, 見詰める, 遣り直す. 94 tests pass.

- 2026-10-16: plan written.
- 2026-10-16: M1 built (`data/jlpt/`, `core/jlpt_levels.py`, `core/test_jlpt_levels.py`; `!data/jlpt/` added to .gitignore).
- 2026-10-16: M2 built as a separate call `VocabReviewApi.getKanjiInfo(language, lemma, lemmaReading)` (not folded into
  `getCardDetail`, which has no lemma and is cached per card). 89 tests pass (`core.test_jlpt_levels`,
  `core.test_vocab_review_api`).
- 2026-10-16: M3 built (`#kanjiStrip` in index.html, `renderKanjiStrip` in app.js, styles in style.css). Verified: JS
  parses and the API returns correct rows on real words; NOT yet checked visually in the live window (needs a manual look).
  Notes from real data: 脳裏 is not on the word lists at all (its kanji 脳/裏 are N2), 隠す is N3 but 隠 is N1 - word level
  and kanji level differ, and both are shown.
