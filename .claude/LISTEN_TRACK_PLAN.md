# Flashcard "Listen" track (hear-first reviews)

Status: plan only, nothing built (2026-10-16).

## Why

User goal: JLPT N2 by July 2027. Known gap: recognises words by sight (kanji) but not by ear, because
Mandarin readings are far from on'yomi/kun'yomi. A Listen track hears the song clip first, text hidden, and
is scheduled by its own FSRS state, so a word can be solid on Reading and still come back as a Listen card.

## Facts checked in the code (2026-10-16)

- Tracks are centralised in `core/vocab_store.py:16` (`TRACKS = ("meaning", "reading", "cloze")`); each track has
  its own FSRS columns per language table (`core/vocab_db.py:213-223`).
- `core/vocab_db.py:237` (`_backfillFsrs`) loops the three track names too. A new track must start as New and must
  NOT be backfilled.
- Audio is the real song clip, played from Python (`gui/vocab_review_api.py:398 playOccurrenceAudio`). There is no TTS.
- `core/label_runs.py:178` has `DEFAULT_CLIP_CHUNKS = 200` (8 s fallback), so the NULL-end bug from
  `.claude/FLASHCARD_AUDIO_PLAN.md` looks handled for linked lyrics. M0 re-checks real coverage.
- `core/vocab_store_ja.py:181` computes `suspended` as meaning AND reading AND cloze. It must stay correct when a
  fourth track exists.
- `markKnown` / `setSuspended` default to `tracks=TRACKS` (`core/vocab_store.py:229,240`). "I already know this"
  must NOT mark Listen as known (reading knowledge is not ear knowledge).

## Milestones (each small, each testable; do them in order)

### L0 - Coverage audit (read only, no code in the app)
Script in the scratchpad: per language, count words with >=1 occurrence whose clip is actually playable
(start/end resolve, audio file found). Print the numbers.
Done when: we know the pool size per language. If Japanese is under ~150 words, fix data first (Part 1 of the audio
plan) before building anything else. Korean can stay out of v1.

### L1 - Schema + store: a fourth track
- Add `"listen"` to `TRACKS`. Add its columns to the migration list in `core/vocab_db.py` for `srs_card_ja` and
  `srs_card_ko` (the same state/step/stability/difficulty/reps/lapses/suspended set, plus `listen_due_ts` and
  `listen_last_reviewed_ts`).
- Exclude `listen` from `_backfillFsrs`.
- `markKnown` skips `listen`. Fix the `suspended` expression in `_CARD_COLUMNS` (ja and ko).
Test (unittest, temp DB): migration on a copy of the live DB adds the columns once and is idempotent; existing
reading/meaning/cloze rows unchanged; `submitReview(.., "listen", ..)` round-trips; `markKnown` leaves listen New.
Done when: migration tested on a COPY of the live vocab DB, then run on the real one.

### L2 - Queue + API: only words you can actually hear
- `pickNextCard` for `listen` only considers words with a playable occurrence (reuse the L0 definition, in SQL or a
  small pre-filter). Per-track new-card cap applies as usual.
- `VocabReviewApi.getNextCard` / `rate` / `previewIntervals` accept `"listen"`.
- A new `getListenCardDetail(vocabId, language, song)` returns the clip's occurrence (group/song/chunks), the line
  text, the target word's span, reading and meaning. It does not re-roll per review.
Test: queue returns only playable words; rating moves FSRS state; Korean returns None until enabled.

### L3 - UI: the hear-first flow (a live-testable v1)
- Add a "Listen" radio under Track in `gui/web/vocab_review/index.html`.
- Card front: auto-play the clip once, show only a big replay button (and a replay-at-0.7x button using the existing
  `rate` parameter). Hide the prompt, answer body, occurrence line and hanja picker.
- Reveal button -> show the line with the target word highlighted, its reading and meaning; then the rating row.
- Auto-play must stop when the card changes (existing `stopAudioIfCardChanged`).
Test hook: a JS test next to `karaoke.test.js` for the state machine (front -> revealed -> rated); live check by hand
on 5 cards.

### L4 - Reveal polish
- Replay with the existing karaoke highlight after reveal.
- "Play last word" jumps to the target word (reuses `playLastWordBtn`).
- Optional: keyboard shortcuts (R replay, Space reveal).

### L5 - Later, only if wanted
- Korean support once L0 shows enough playable clips.
- Weak-word report: words failed on Listen but passed on Reading (the "I know it by sight" list).
- A spoken-audio source (TTS or JLPT-style clips) to complement sung audio.

## Risks / decisions already made

- Sung audio is harder than speech (melody, stretched vowels, backing mix). Fine for ear training; not a substitute
  for JLPT listening drills.
- A separate track costs a DB migration on live data. We test on a copy first.
