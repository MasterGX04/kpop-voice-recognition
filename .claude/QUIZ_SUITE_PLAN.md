# Quiz suite: multiple-choice quizzes that test knowing, not memorizing lyrics

Status: M0, M1, M2 done (2026-10-17). Next: M3, after the user play-tests M2 (plan says stop and re-plan after M2). Results are in the "M0 results" and "M1 status" sections below.

## Why

The current Cloze track (`core/cloze.py`, `renderCloze` in `gui/web/vocab_review/app.js`) blanks a word out of a real
lyric line and asks for it typed. That is free recall, so it tests "do I remember this song". The user reads Japanese
well and recognises kanji through Mandarin, so recognition (multiple choice) is the right mode now. The goal is to
turn the sight knowledge into hearing/speaking knowledge, starting with quizzes that don't require memorized lyrics.

User decisions so far: wants all five quizzes below planned together. Still open (ask at M1): Japanese first vs
Korean first (assume Japanese; Korean data is thinner), and whether MC replaces the typed cloze or sits beside it
(assume a toggle, typed stays).

## Facts checked in the code

- `core/cloze.py`: `buildClozeCard(language, lemma, lyricLine)` returns `{blankedLine, answerSurface, gloss}`;
  matches by LEMMA via the existing grammar breakdowns; `orderOccurrencesForCloze` prefers short lines.
- `core/gemini_client.py`: has `RESPONSE_SCHEMA`, `GRADE_SCHEMA`, `gradeTranslation`, `explainLine`, an on-disk cache
  in `gemini_cache/`, `PROMPT_VERSION`, `DEFAULT_MODEL = "gemini-3.5-flash-lite"`. Reuse its client/cache helpers.
- `gui/vocab_review_api.py` already exposes `getClozeCardDetail`, `gradeTranslation`, `explainGrammar`.
- Distractor data on disk: `core/jlpt_levels.py`, JMdict index (`lookupJapaneseMeaning`), CEDICT index
  (`lookupChineseCognate`), kanji on/kun data and `classifyReading` in `core/kanji_reference.py`,
  `core/korean_hanja.py`, and the JA/KO grammar breakdowns (`entries` carry `role`, `lemma`).
- Tracks are listed in `core/vocab_store.py` (`TRACKS`) with FSRS columns per language in `core/vocab_db.py`; the
  Listen plan (`.claude/LISTEN_TRACK_PLAN.md`) documents the pitfalls of adding a track (backfill, `suspended`,
  `markKnown`). Read it before adding any new track.
- NOT yet verified (check in M0): how `rate`/`submitReview` map a correct/wrong answer to a rating; the exact
  `TRACKS` tuple contents today; whether `core/grammar_miner.py` already yields particle/ending slots usable for Q4.

## M0 results (2026-10-17, read-only on `data/vocab_srs.db`)

- Japanese vocab: 556 words, 535 contain kanji. All 556 have at least one occurrence with a lyric line.
- FSRS state 2 (Review): reading 214, meaning 26, cloze 15. **~215 words are in Review on at least one track and all of
  them have a lyric line**, so the "known words" pool for Q1-Q3 is ~215 Japanese words. Fine for v1; it grows as the
  Reading track is reviewed.
- Rating map (from `core/srs_fsrs.py` `RATINGS` and `VocabReviewApi.rate`): `submitReview(vocabId, track, rating)` takes
  `"again" | "hard" | "good" | "easy"`. MC mapping: correct -> `good`, wrong -> `again`, optional "guessed" -> `hard`.
  `easy` is not auto-assigned. No new API is needed; MC reuses `rate`.
- `TRACKS` is `("meaning", "reading", "cloze")`. MC quizzes in M2-M5 reuse the `cloze` track's FSRS state. No migration.
  Q2/Q3 sharing the `cloze` card state is a decision to revisit at M3 (a separate track costs a migration).
- Distractor yield on a random 50 of those words (default strategy mix): **word kind gives 3 options for 49/50; reading
  kind gives 3 options for 22/50.** The reading shortfall is mostly single-kanji kun words (早い, 来る, 恋) that have
  few believable confusions. Plan for it: M3 shows 2-3 options when only that many are believable, and falls back to the
  word-kind quiz for words with no reading distractors (御, 又). Possible later boost: a "similar sound" strategy.
- JMdict part-of-speech gotcha: suru-nouns (伝聞) are also tagged "suru verb - included", so they must be treated as
  nouns (fixed in `_posClass`).

## M1 status

Built `core/distractors.py` + `core/test_distractors.py` (20 tests pass, `venv/Scripts/python.exe -m unittest
core.test_distractors`).

- `buildDistractors(kind, language, answer, context=None, n=3, rng=None, strategies=None)`; Japanese only, any other
  language returns `[]`. Seeded `rng` is reproducible.
- kind `"word"`: strategies `sharedKanji`, `posLevel` (default) and `homophone` (opt-in: a homophone is a second right
  answer unless the prompt shows the meaning). Every candidate must have the same part of speech and a lemma length
  within 2 of the answer (otherwise the answer leaks); common words only (JMdict priority tag, nf <= 30); synonyms are
  rejected by a gloss-overlap guard. Results carry `text, reading, gloss, why, strategy`.
- kind `"reading"`: strategies `kanjiReading` (another on/kun'yomi of one kanji, okurigana kept), `longVowel`, `sokuon`
  (only the real assimilation patterns, e.g. がくこう <-> がっこう), `voicing` (never the first or last mora). Any real
  JMdict reading of the same surface is rejected (日本 = にほん and にっぽん).
- Not in M1 (deliberately): inflecting distractors to the blank's form (M2), the false-friend list (M4), particle and
  ending slots (M5), Korean (distractor module returns `[]`; revisit after Japanese M2).
- Known weak spots seen in the eyeball pass: a few kun-reading swaps are clunky (ふたたびり for 二人); `longVowel` "added"
  is only attempted for お/え columns; words whose JLPT level is unknown get no `posLevel` options.

## M2 status (built 2026-10-17; verified by tests + a headless-browser run on a COPY of the live DB, not yet play-tested)

What was built:
- `core/ja_inflect.py` (+ `test_ja_inflect.py`): a small inflector keyed on UniDic's cForm strings. Regular godan,
  ichidan, suru-compounds and i-adjectives; everything else (来る, ある, いい/よい, ずる verbs, honorifics) returns None.
  Checked against the saved lyrics: 197 real inflected tokens re-derived exactly from lemma + cForm, 0 wrong. The
  mismatches that remain are lines that spell the word differently from its dictionary form (kana, variant kanji,
  potential forms), and those are skipped, never guessed.
- `core/cloze.py` `buildClozeChoiceCard(language, lemma, lyricLine, n=3, rng=None)`: the typed card plus `choices`
  (`text, reading, gloss, why, correct`) and `answerIndex`. Options are inflected into the blank's form; a sound-change
  form (聞い/飲ん) only offers verbs that take the same following た/だ. When the line writes a kanji word in kana
  (ひとり for 一人), every option is shown in kana. Returns None (caller falls back) when the surface can't be
  reproduced or fewer than 2 believable wrong options exist.
- `core/distractors.py`: new `transform` hook, `conj` per pool word, `warmUp()` (thread-safe pool build, ~3 s),
  `_posClass` fixed to call a word a verb only when JMdict gives it a conjugation class (suru-nouns carry
  "intransitive verb" tags and were leaking in as verbs; found by a test), unlisted-level words now match other
  unlisted words.
- `VocabReviewApi.getClozeCardDetail(..., choice=False)`: with `choice=True`, first occurrence that yields a choice card,
  else the typed card (no `choices` key). The API warms the distractor pool and tagger on a daemon thread at startup.
- UI (`index.html`, `app.js`, `style.css`, new `choice_quiz.js` + `choice_quiz.test.js`): a "Multiple choice" toggle in
  the Cloze panel (Japanese only, remembered in localStorage, on by default), options 1-4 by click or key, correct =
  green / wrong = red, each option's reading, meaning and why-it-was-offered shown after answering, then the normal
  rating row with the suggested rating outlined (correct -> Good, wrong -> Again). Enter or Space accepts the suggestion;
  Hard/Easy stay available by hand. Words with no choice card show the typed cloze with a short note.

Coverage on the live vocab (556 Japanese words, first usable occurrence per word): 469 get multiple choice (84%), 43
fall back to typed, 19 kana-only words fall back to typed, 25 have no cloze card at all (pre-existing: the lyric spells
the word differently from the stored lemma, e.g. 想う vs 思う; typed cloze has the same gap).

Known gaps, none blocking:
- Kana-only words (そう, ずっと, もう): `data/jmdict/index.json` is keyed by kanji spellings only, so there is no kana-only
  word pool. Typed cloze is used. Fixing it needs another dictionary source.
- Ambiguity guard is gloss-overlap only. A wrong option can still fit the sentence by meaning (e.g. 大丈夫 vs 無理).
  If play-testing finds these, add a "this is also correct" button that logs the pair to a blocklist.
- The 43 kanji-lemma fallbacks are mostly variant spellings (出逢う) and irregular forms (信ずる, 得る).
- Browse order puts kana-lemma words first, so the first ~20 cards in Browse mode are mostly typed. Study mode is
  unaffected.
- Korean is untouched: no toggle, typed cloze only.
- `rate()` still records the quiz result on the shared `cloze` track (no migration).

## M3 status (built 2026-10-17; tests + headless-browser run on a COPY of the live DB, not yet play-tested)

Kanji -> reading lives on the **Reading track**, not a new track: the Reading card used to show the reading and meaning
immediately (nothing was being tested), so with "Multiple choice" on it now shows the word, hides the answer, and you
pick the reading. The answer, meaning and kanji strip appear after you pick; the suggested rating (correct -> Good,
wrong -> Again) is outlined. It uses the Reading track's existing FSRS state, so no migration. The earlier decision
about a separate track is resolved as "share".

- `core/reading_quiz.py` `buildReadingChoices(language, lemma, reading)` + `test_reading_quiz.py`; API
  `getReadingChoices(language, lemma, lemmaReading)` (ok(None) -> page shows the plain card with a note).
- The "Multiple choice" toggle moved next to the Track radios and now covers Cloze and Reading (hidden for Meaning and
  Korean). `ChoiceQuiz.quizKind()` decides which quiz a card gets; keys 1-3/4 and Enter work on both.
- Distractor quality fix found by eyeballing: "long vowel added" is only used for words with an on'yomi part
  (あまえいる for 甘える was an obvious fake). Cost: fewer options for native words.
- New `naiveReading` strategy (user hit 頑張る falling back): glue each kanji's own on/kun reading together, keeping
  written okurigana (頑張る -> がんちょうる, がんはる). This is the real confusion for jukujigo words, where no per-kanji
  swap exists. The page note no longer claims "no kanji" (it was wrong for words that have kanji).
- New `similarSound` strategy (user asked, using 覚悟 as the example, which had only かぐご before): swap ONE mora for a
  close one, keeping every result a real kana mora. Close consonants k/t, g/d, s/h, z/d, n/r, n/m, m/b, r/d with the
  vowel kept; close vowels a/o, u/o, i/e, i/u with the consonant kept; the small kana of a digraph (しゃ/しゅ/しょ).
  Never touches っ/ん/ー, the second half of a long vowel, or okurigana the word writes (甘える keeps える). 覚悟 now offers
  かくど, たくご, かこご, かくが and more. This is also the engine the Listen "which did you hear" quiz (M7) needs.
- Coverage on your 231 Reading-Review words: 220 (95%) get choices, 11 show the plain card. History: 70% with fake long
  vowels, 57% after removing them, 68% with `naiveReading`, 95% with `similarSound`.
- Fixed in M2's note: the typed-cloze fallback has no text box (it is Reveal + self-rate); the note now says so.
- Not done: audio of the correct reading after answering (needs a playable occurrence; kept out of v1).

## M4 status (built 2026-10-17; Python tests pass, page checked headlessly on a COPY of the live DB, not yet play-tested)

User decision: the Meaning track is redundant (reading and meaning are learned together), so it is **dropped from the
page** and M4 became extra question types on the Reading card instead of a new track. The database columns for the
Meaning track are untouched (no migration, old reviews stay as history); only the radio button is gone.

A Reading card (with "Multiple choice" on) now asks one of three questions, chosen at random per card:
- **reading** (M3): word on screen, pick how it is read.
- **word**: kana + English meaning on screen INSTEAD of the word, pick the kanji word. Homophones are offered because the
  meaning is shown (橋 はし -> 箸, 端). While it is pending the lyric line, Chinese cognate and grammar panels are hidden
  too, because they would show the kanji.
- **falseFriend**: for lemmas on `data/false_friends.json`, the word is on screen and you pick its real Japanese meaning;
  the Mandarin sense ("toilet paper" for 手紙) is always one of the wrong options. Half the time a false-friend word gets
  this one first.
All three share the Reading track's FSRS state (user chose this over a separate track). Correct -> Good, wrong -> Again.

- `core/false_friends.py` + `data/false_friends.json`: 27 hand-curated entries, each Mandarin meaning checked against
  CC-CEDICT. NOT auto-generated: a gloss-overlap scan of the user's vocab found near-synonyms (永遠, 孤独), not traps,
  so it would have taught wrong entries. The quiz only uses entries for words the user actually has, so the list pays
  off as vocab grows. Add an entry by hand: `{"lemma", "zh", "note"}`; `core/test_word_quiz.py` validates the file.
  Dropped after review: 先生 (Mandarin also means teacher), 床 (same meaning).
- `core/word_quiz.py` (`buildWordChoices`, `buildFalseFriendChoices`, `buildQuestion`); API `getQuizQuestion(language,
  lemma, lemmaReading, gloss)` replaces the page's use of `getReadingChoices` (that method stays).
- Page: `#standardView[data-pending]` = question type, with CSS hiding what would give each type away; the prompt never
  flashes the word while the type is loading; `#questionLabel` names the question.
- Hear-first (added after the first M4 build, user request): a "word" question auto-plays the card's own song line
  (its text is hidden) with "Play clip" and "Slow" (0.7x) buttons and an "auto-play" checkbox (remembered). It plays
  the WHOLE line, not the word's position, so a short word in a long line can be hard to pick out. Improving that needs
  the word's onset (karaoke.js has an estimator); not done.
- Playtest on TWICE / Funny Valentine (24 cards, page driven headlessly against a COPY of the DB, real audio engine):
  9 word, 12 reading, 3 plain (kana-only lemmas) questions; every clip, Slow and Play call returned ok; position advanced
  and stopped as expected. Nobody listened to it, so whether the clip makes the word audible is untested.
  CORRECTION: an earlier note here said BTS "Let Go" had no audio. It does (`training_data/BTS/Let Go.wav`; the lookup
  already tries .wav, .flac, .aiff, .aif, .m4a, .alac, .aac, .mp3, .ogg, .opus, .wma in that order). The real bug:
  `GroupRegistry.getGroupMediaDir()` returned the RELATIVE default `.\training_data\{group}`, so audio was found only
  when the process ran from the project root (the test harness did not). Fixed: relative media folders now resolve
  against the app root (`core/group_registry.py`, tests in `core/test_group_media_dir.py`). Groups with an absolute
  `mediaDir` saved in their manifest (TWICE) were never affected.
- Option-quality notes from that run: 重要 was offered 貴重 ("valuable"), close enough in meaning to feel ambiguous (the
  gloss-overlap guard only catches shared English words); a few word-question options are random and easy (集中 ->
  生中継, 日帰り).
- Meaning-track code in the back end is unused but kept.

## Design rules (all quizzes)

1. **Wrong answers must be plausible, never random.** Distractor quality is the whole feature. One shared module
   builds them; every quiz uses it.
2. **Local first, AI only where it adds something** (Q5). Distractors are generated from local data and unit-tested
   without network.
3. **Quiz on words the user already has (state Review), not New**, as requested: the point is transfer of known sight
   knowledge. New words stay on the Meaning/Reading tracks.
4. **One correct answer.** Every question is checked so no distractor is also valid (e.g. a distractor that is a
   synonym fitting the blank). Reject and resample on any doubt; a smaller option count beats an ambiguous one.
5. **Options are shuffled; position of the answer is random** and the answer is never inferable from length or script.
6. **Grading to FSRS:** correct -> Good, wrong -> Again. Optional "slow/guessed" button -> Hard. Decide the exact map
   in M0 after reading the existing rate code. Don't bypass FSRS.
7. Small milestones, each with a test hook (unittest in `core/`, node test next to `quiz_format.test.js`, and a live
   check by hand).

## Shared building block: `core/distractors.py` (M1)

Pure functions, no I/O beyond the existing indexes. Strategies, each returning candidates tagged with why they were
picked (the tag is shown after answering as a teaching note):

| Strategy | Used by | Example (answer 挑む) |
|---|---|---|
| same POS + same JLPT level | Q1, Q3 | 進む, 頼む |
| shares a kanji with the answer | Q1, Q3 | 挑戦, 挑発 |
| Mandarin false friend (same kanji, different Japanese meaning) | Q3 | 手紙 vs "toilet paper" cue |
| reading confusion: on<->kun swap, long vowel dropped/added, small っ dropped, ゆ/よ, rendaku | Q2 | ちょうむ, いどむ, どむ |
| homophone (same reading, different kanji) | Q3 | 同じ読みの別語 |
| same slot, other filler (particle / ending) | Q4 | は/が/を/に, て/た/ない form |

API sketch: `buildDistractors(kind, language, answer, context, n=3, rng) -> list[{text, why}]`. Deterministic with a
seeded `rng` so tests are stable. Must dedupe, drop the answer and anything with the same reading/meaning as it,
and return fewer than `n` rather than junk.

## Milestones

### M0 - Read-only verification (no app code)
Confirm the "NOT yet verified" items above. Script in the scratchpad: for Japanese, count words in Review state
with >=1 usable occurrence line, and how many distractor candidates each strategy yields on a sample of 50 words.
Done when: pool size per language is known and the rating map for MC is written into this file.

### M1 - Distractor engine (Q1/Q2/Q3 foundation)
Build `core/distractors.py` + `core/test_distractors.py`.
Tests: answer never in the output; no duplicate surface or reading; seeded rng is reproducible; each strategy on
hand-picked words (挑む, 手紙, 勉強); returns <n when pool is thin; a "validity guard" test where a known synonym is
excluded.
Done when: tests pass and a printed sample of 20 words looks plausible to the user (live eyeball check).

### M2 - Q1 Contextual cloze, multiple choice (FIRST SHIPPED QUIZ)
- Extend `getClozeCardDetail` (or add `getClozeChoiceDetail`) to return `blankedLine`, `choices` (4, shuffled),
  `answerIndex`, the gloss, and a `why` per distractor.
- Reuse `orderOccurrencesForCloze` and the short-line preference. Options are inflection-matched: distractors are
  conjugated to the same form as the blank, otherwise the grammar gives the answer away (key detail; test it).
- UI: a "Choice" toggle in the cloze panel; four buttons, immediate colour feedback, then the existing rating row
  or auto-rating (decision from M0). Keyboard 1-4.
Test: node test for the state machine (front -> answered -> rated); unit test that the blanked line + answer
reconstructs a real line; live check on 10 cards.
Done when: user plays a full session and says the answers can be reached without recalling the song.

### M3 - Q2 Kanji -> reading
- Card: a word (or kanji compound the user already has) with the sentence line optional; choose the reading.
- Distractors: reading-confusion strategy. For compounds, show on/kun-swapped versions of each kanji so the quiz
  trains exactly the Mandarin-to-Japanese gap.
- Audio: after answering, play the correct reading (song clip if a playable occurrence exists, else none for v1).
Test: reading-confusion unit tests with kanjidic-backed fixtures; JS state test shared with M2's component.
Done when: a session of 20 cards runs and the post-answer "why" notes read correctly.

### M4 - Q3 Reading -> word (and false-friend drills)
- Prompt: the kana (optionally with the clip played first). Choose the right kanji word, or choose the right
  Japanese meaning for a word whose Mandarin meaning differs (false-friend mode).
- Distractors: homophones, shares-a-kanji, and false-friend set. Seed a small hand-curated false-friends list
  (`data/false_friends.json`) and let the CEDICT comparison add candidates for review, not auto-trusted.
Test: homophone strategy yields different-kanji same-reading words; false-friend list loads and validates.

### M5 - Grammar quizzes  [RE-SCOPED 2026-10-17 on the user's direction, not built]

User direction (replaces the particle / verb-slot cloze sketch): (1) take a verb or adjective and make the learner PARSE it,
or (2) give a word or sentence and have the learner SELECT WHICH GRAMMAR it is; use Gemini where it helps; focus on the
grammar that matters most for N3 and N2. (The standing goal is N3 plus conversational, N2 deferred, so N3 comes first.)

**STATUS 2026-10-17: G1 ("Parse it") is BUILT (M5.0 + M5.1 + a first M5.2 tally); G2 is next and not started.** User decisions:
G1 first, then G2 using the draft N3/N2 list below as the seed for Gemini; the user has no view on priorities, so the list
stands as drafted. Scheduling decision: not asked again, took the recommended default (no FSRS; an accuracy tally per
grammar point; a separate "Grammar" track button that does not use the due queue).
- `core/verb_chain.py`: rule-based chains (voice: causative / passive / potential / causative-passive; want-to; ている,
  てしまう, ておく, てみる; polite ます forms; negative; past, て, ば, volitional, imperative; i-adjectives) for regular
  godan, ichidan, 行く, する-verbs, 来る (kanji spelling) and regular i-adjectives. Every chain is checked against UniDic
  (`verifyChain`: the tagger must cut the word into exactly the generated pieces and agree on each helper's form); a chain it
  disagrees with is never asked. Audit on the user's vocab: 231 usable words (124 godan, 71 ichidan, 33 i-adjectives, 1 each
  of する / 来る / 行く), 42,479 chains, 97% verified, every word has at least 9 verified chains. Not covered: other
  irregulars, na-adjectives, kana-spelled 来る, contracted forms (飲まされる), 75 of the user's verbs/adjectives whose class
  is unsupported (mostly する-nouns and kana spellings).
- Two question types: "parse" (pick the breakdown of a shown form) and "build" (pick the right surface for a named
  form). Wrong options are other real chains with a different surface, nearest first. After answering: the pieces with
  what each is, plus how the form is built.
- `core/grammar_quiz.py` (word choice), `core/grammar_tally.py` + new table `grammar_tally` (a NEW table only, created by
  the schema script; existing tables untouched), API `getGrammarQuestion(level)`, `recordGrammarAnswer`, `getGrammarStats`.
- Page: a "Grammar" track button, difficulty (1-3 endings or mix), keys 1-4 / Enter, session score, a collapsible
  accuracy list (weakest first). Playtest: 20 questions headlessly on a COPY of the DB, all behaved.
- Known: some generated forms are grammatical but odd in real speech (走れてみる); the page says so. The "parse" options
  vary mostly in the last ending, so they are close by design.

**Findings that shape the design (read-only audits, 2026-10-17):**
- UniDic (via `core/grammar_breakdown.py`) splits a conjugated word into its parts reliably enough to CHECK against:
  食べさせられなかった -> 食べ(連用) + させ(causative) + られ + なかっ(neg) + た(past). It is NOT reliable enough to be the
  source of truth: it mis-segmented 考えさせる (考え as a noun), and られる / れる are passive, potential and honorific at
  once, which the tagger cannot tell apart.
- So the parse quiz must be GENERATED by rules (answer known by construction) and then verified by a tagger round-trip,
  skipping any chain the tagger disagrees with or whose meaning is ambiguous. Wrong options are other chains whose
  surface differs. This needs `core/ja_inflect.py` extended beyond single forms to auxiliary chains.
- 250 of 262 lyric lines contain grammar tokens, but pop lyrics rarely hold long chains: 185 verb/adjective + ending slots
  in 134 lines, mostly て (59), ない (22), てる (21), た (20), たい (13). Lyrics are good for the pattern-spotting quiz, not
  enough for chain parsing; chain parsing is driven by the learner's own verbs instead (no lyric memory needed).
- `data/grammar/patterns.json` has 13 patterns and no levels. A curated N3/N2 list has to be added (see below).
- Korean breakdown does not split particles, so Korean is not a v1 target.

**Two quizzes:**
- **G1 "Parse it"** - a verb or adjective from the learner's own vocab, put through a generated chain (食べる -> 食べさせられなかった).
  Direction A: pick the breakdown ("causative -> passive -> negative -> past"). Direction B: pick the right surface for a
  named form ("past negative causative of 飲む"). Fully local and provable, no AI. Distractors are other chains with a
  different surface (causative vs passive swapped, negative before vs after the aspect, wrong stem). Covers the N3 core:
  て / た / ない / ば / たい, potential, causative, passive, volitional, imperative, ている / てしまう / ておく.
- **G2 "Which grammar?"** - a sentence containing one N3/N2 point; the learner picks which grammar it is (pattern + meaning)
  from a confusable group (ことにする / ことになる, ように / ために, はず / わけ / べき). Sentences come from (a) the learner's
  own lyrics when the pattern occurs, (b) Gemini-written sentences for the points that don't, built from vocab the learner
  already knows. Ground truth is the curated list, never Gemini's opinion.

**Where Gemini helps (and where it must not be trusted):**
1. Writing example sentences for a grammar point from the learner's known vocab. Cached per (point, vocab, prompt version).
   Local check: the pattern's literal text must appear in the sentence, and the vocab must be within the learner's range.
2. Confirming a sentence is natural and that the OTHER options in a confusable group do not also fit (the same
   ambiguity problem that sank the particle idea). One call per sentence, cached; an "also correct" report button blocklists a pair.
3. After answering: a short "why this pattern, not that one" explanation, reusing `explainGrammar` / the existing cache.
4. Later (M6 style): the learner writes their own sentence with a pattern and Gemini grades it, reusing the translation
   grader. Production practice, not recognition.
Not allowed: Gemini deciding what the right answer is. The grammar list and generated chains are the source of truth.

**Draft N3 / N2 priority list (from standard curricula and general usefulness; NOT an official list - the JLPT publishes
none - so treat the order as judgment. To be reviewed by the learner before it becomes data/grammar/jlpt_points.json
with fields: pattern, level, connection, meaning, confusableGroup, priority):**
N3, in rough priority for speech and lyrics:
1. ことにする / ことになる (decide / it has been decided)  2. ようにする / ようになる (make sure to / come to be able)
3. て-form aspect: ている / てしまう / ておく / てみる / てくる / ていく  4. Conditionals ば / たら / と / なら
5. Causative させる, passive られる, potential, and causative-passive  6. らしい / そうだ / ようだ / みたい (hearsay, appearance, conjecture)
7. はず / べき / わけ (はずだ, はずがない, わけではない, わけにはいかない)  8. ために / ように (purpose)
9. たばかり / ところだ (just did / about to / in the middle of)  10. ながら / つつ  11. ても / のに / ので / けど (concession, reason)
12. ことがある / かもしれない  13. ずに / ないで (without doing)  14. てもらう / てくれる / てあげる (giving and receiving)
15. ば～ほど / くらい  16. について / として / によって / に対して
N2, after N3 is solid:
1. わけにはいかない / ざるを得ない  2. に違いない / かねない / かねる  3. ものの / にもかかわらず / ながらも / くせに
4. うちに / ついでに / おかげで / せいで  5. にとって / に関して / によると  6. てたまらない / てならない / ようがない
7. ことはない / ものだ / ことだ (advice, general truth)  8. をきっかけに / を通じて  9. たとたん / 次第 / がち / っぽい / きる

**Decisions needed before building:**
- Is G1 (Parse it) first, then G2? (G1 is local and provable; G2 needs the curated list and Gemini.)
- Is the draft list above right for you (add, drop, reorder)? It becomes the data file.
- What gets scheduled? Still open from the earlier scope: (a) no FSRS in v1, an accuracy tally per grammar point
  (recommended), (b) a new `grammar_card` table with its own FSRS state, (c) not the word's Cloze state.
- Where does it live? A third "Grammar" track button that does not use the due queue (recommended).

**Proposed milestones:**
- **M5.0** Extend `ja_inflect` to chains with a tagger round-trip check; measure how many chains per verb verify. Read-only audit.
- **M5.1** G1 questions + page ("Grammar" track, 1-4 keys, instant feedback with the breakdown) + tests. Local only.
- **M5.2** `data/grammar/jlpt_points.json` (the reviewed list) + validation test; per-point accuracy tally.
- **M5.3** G2 with lyric sentences first (pattern matcher over the existing breakdown, 13 patterns grown from the list).
- **M5.4** Gemini sentence generation + confusable check + cache + report button.

**Risks:** UniDic segmentation errors (every generated chain must pass the round-trip or be skipped); られる ambiguity
(label it "passive / potential" or avoid the ichidan surface); Gemini writing sentences that are unnatural or too hard (local
checks plus the report button); the curated list being wrong or mis-levelled (the learner reviews it before use).

### M6 - Q5 Fresh AI sentences (no lyric memory possible)
- New Gemini call in `core/gemini_client.py` (own `RESPONSE_SCHEMA`, bump/branch the cache key, so it doesn't
  clobber `PROMPT_VERSION` for explanations): input = a known word + user JLPT level; output = 1-3 short natural
  example sentences at or below that level, with the target word, a blanked version, 3 distractors that do NOT
  fit, and a one-line reason each is wrong. Use `temperature` low.
- Verification layer (cheap, local): the answer must appear verbatim in the sentence; vocab must be in the user's
  known range via `jlpt_levels` (reject sentences with too many unseen words); distractors must differ from the
  answer. Anything failing is discarded, never shown.
- Cache per (word, language, PROMPT_VERSION); pre-generate in a batch when the app is idle so a review never waits
  on the network; fall back to M2 lyric cloze if the cache is empty or offline.
- Reuse the existing grader for an optional typed-answer variant (user writes the word, AI grades), since that is
  already built.
- Cost guard: a per-day call cap and a visible counter; model stays the Flash-Lite default.
Test: schema validation with canned fixtures (no network in tests, matching `test_gemini_client.py` style);
verification layer rejections; cache hit path. Live check: 20 generated cards read natural to the user.

### M7 - Listening and speaking follow-ups (separate plans when started)
- **Listen MC:** after the Listen track from `.claude/LISTEN_TRACK_PLAN.md` exists, add a "which did you hear"
  question with minimal-pair distractors (long vs short vowel, っ vs none, voiced vs unvoiced). Reuses M1's
  reading-confusion strategy. Needs the Listen track first.
- **Speaking / shadowing:** record the user saying a line, transcribe locally (faster-whisper; verify it installs
  on py3.13 `venv/` before committing to it), diff against the target at the mora level, and show which mora
  missed. Gemini audio input is the alternative; compare on 10 recordings before choosing. Largest feature; do
  last. Write `.claude/SHADOWING_PLAN.md` when reached.

## Order and dependencies

M0 -> M1 -> M2 (usable quiz) -> M3 -> M4 -> M5 -> M6. M7 is independent of M3-M6 but needs M1 for Listen MC.
Stop and re-plan after M2: the real play-test will say whether the distractors are too easy or too ambiguous.

## Risks / things to watch

- **Ambiguous distractors** (a second valid answer) destroy trust fast. The guard in rule 4 and M5 matters more
  than the number of quiz types.
- **Too-easy distractors** (random words) make MC trivially solvable by elimination. Same-POS/level/shared-kanji
  keeps it honest.
- **Inflection leaks:** an unconjugated distractor among conjugated choices gives the answer away (M2).
- **Sung audio isn't speech** (see Listen plan); fine for ear training, not a replacement for JLPT listening drills.
- **AI sentence quality** (M6): Flash-Lite can write unnatural or too-hard Japanese; the verification layer plus the
  user's eyeball check on the first 20 is the safety net. Don't auto-publish AI sentences into the main queue
  without that check.
- A new track costs a live-DB migration. If MC quizzes only change the Cloze track's UI (M2-M5), no migration is
  needed; keep it that way unless the user wants separate FSRS state for them. Q2/Q3 may deserve their own track
  (a word can be solid on cloze and weak on reading-by-ear); decide at M3 and follow the Listen plan's migration
  rules (test on a COPY first).
