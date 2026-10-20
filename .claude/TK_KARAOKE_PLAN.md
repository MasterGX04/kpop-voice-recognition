# Tk LyricBox Karaoke - Reusing the Flashcard Karaoke Engine

**Status: TK1-TK5 built (2026-10-04); TK6 parts 1 and 2 built (syllables, kanji/kana split, character step).** Supersedes Part 3 (T1-T5) of `.claude/KARAOKE_PLAN.md`,
which predates the pause-marker / tap-along / syllable work. Update each milestone's status here as it ships, in the
same build-log style as `KARAOKE_PLAN.md`.

Basis: read-through of the code (no prototype run). Claims marked *inference* are untested.

## Verdict

Most of it is reusable as is. The timing engine is pure Python and already shared, so the Tk work is a renderer plus a
small loader, not a second implementation.

## What already exists

| Need | Already built | Where |
|---|---|---|
| Word / syllable start times per lyric | `timeLine(text, language, spanStart, spanEnd, rows, members, anchors, unit)` returns absolute chunk numbers per word, and per-syllable times under `syllables` when `unit="syllable"` | `core/karaoke_timing.py:485` |
| Saved tap-along takes (exact tapped times) | `tap_store.getTake(group, song, key, words)` | `core/tap_store.py:63` |
| Per-lyric span (start, end) | `resolveAllSpans(labels, lyrics)` | `core/label_runs.py:377` |
| Strip pause markers, `\|`, split-kanji annotations | `stripForDisplay`, `stripAll` | `core/lyric_text.py` |
| Playback clock | `PlaybackClock.currentMs()`; `updateChunk` already turns it into a chunk every 40 ms and calls `renderLyrics(chunk)` | `core/playback_clock.py:106`, `gui/audio_tester.py:4136` |

The flashcard's JS clock was the hard part (bridge latency, `startedAtMs`). Tk has the real audio clock, so
"is this word lit?" is just `word.startChunk <= chunkIndex`.

## What's missing

1. **Timing glue lives in the web API.** `_timingText` and `_timed` (`gui/vocab_review_api.py:387-424`) pick the raw
   lyric, run `timeLine`, and apply a saved take. Move them to a core module, e.g. `core/line_timing.py` with
   `timedLyric(group, song, entry, labels, span)`. The API then calls it too, so the two surfaces cannot drift apart.
2. **`LyricBox` has no span or timing.** Each box has `startChunk` and `linkedLabel` but no `endChunk`. At load, call
   `resolveAllSpans` once per song (`LyricsEditor._entryFromLyricBox`, `gui/lyrics_editor.py:186`, already builds the
   entry format), then `timedLyric`, and cache the result on the box.
3. **Per-token canvas items + an update method** (below).

## Design for the lyrics box

**One canvas text item per token, changed with `itemconfig(fill=...)`.** Simpler than the dim+lit item pairs in the old
T2: "dim" is the member colour blended toward white, "lit" is the full colour. Half the items; `setPosition` still moves
everything through `textItemOffsets`, so movement code is untouched. Register items in `textOnlyItems` so the background
card fit keeps working.

**Build inside `_createColorCodedText`** (`gui/lyrics_box.py:758`). Today it splits only on `|` for colour changes.
Walk the timing `pieces` instead and compute each piece's character offset; the colour index is the count of `|`
before that offset. Place each token at `font.measure(prefix)`, not by summing item widths, so kerning in mixed
Latin/Hangul lines cannot drift. Tk lines break only on `\n`, so layout is simple.

**Lighting rules (same as the web version):**
- A kana-only word lights syllable by syllable. Needs the syllable labels to concatenate back to the word's
  characters; if they don't (ー / っ expansions, katakana vs hiragana, を read as お), fall back to lighting the whole
  word, as the web page does.
- A kanji word lights as a whole at its start.
- No kana-over-kanji in Tk (a canvas has no ruby text; not the goal).
- Ad-lib boxes use `createAdLibDisplay`; decide separately whether they get karaoke.

**`LyricBox.updateKaraokeForChunk(chunk)`**, called from `renderLyrics` right after `setPosition`
(`gui/audio_tester.py:3283`):
- Keep a sorted list of token start times, `bisect` for the lit count.
- Compare against the cached lit count; `itemconfig` only the tokens that changed (usually zero or one per frame).
- If the chunk went backwards (a seek), recompute the whole box. This keeps it a pure function of the chunk, which
  video export needs (export drives `renderLyrics` on a fixed timeline; `isExportingVideo`).
- Pass `playbackTime / 40.0` (float) if sub-chunk precision is wanted; the int chunk is fine for pop.

**Resize.** `rebuildForResize` deletes and recreates all items, so reapply the cached lit count afterwards. Do NOT
recompute timing on resize (fugashi + the DP are the expensive part). Key the timing cache on (text, span, labels hash,
take) and invalidate only when one changes. Compute lazily or once at song load, not per frame.

## Where Tk is limited

- **No smooth wipe.** A canvas cannot clip text or fill a gradient. The curtain-rectangle idea only works for a single
  colour on a white card. Ship pop first. Cheap substitute for long held syllables: step character by character
  within the syllable.
- **Timer jitter.** `after(40)` on Windows fires at ~15 ms granularity; highlights can land up to ~50 ms late. Fine
  for pop.
- **Export.** Pure-function-of-chunk design should work unchanged; verify ~5 exported frames (PrintWindow capture).

## Open risk: seek offset (inference, untested)

`KARAOKE_PLAN.md` records that the MP3 `start=` seek lands 76-99 ms early, and says clock-vs-audio offsets do not
cancel in Tk the way they do in the flashcard. From the code, `calibrateLag` measures `median(tap - rowStart)`, which
absorbs human reaction lag AND any constant seek offset together, so saved takes should already be in true song time
whenever a take has 2+ row starts. Takes with fewer fall back to the 150 ms guess (`TAP_LAG_MS`); those are the ones to
spot-check. Live check: play a tapped song from 0 and from the middle and compare highlight timing.

## Milestones (small, each with a live check on temp copies, per project convention)

- **TK1 (DONE)** Extract `core/line_timing.py` from the API (`_timingText`, `_timed`); the API calls it. Tests in `core/`;
  the existing `core/test_vocab_review_api.py` cases must stay green. Run with `venv/Scripts/python.exe`.
- **TK2 (DONE)** `LyricBox` gets its span + cached timing; no drawing change. Live: print the lit set against the chunk for a
  real card (e.g. Doughnut, a card with a saved take).
- **TK3 (DONE)** Per-token items in `_createColorCodedText`. Live: with everything dim or everything lit the card must look
  identical to today (same width, same background fit, `|` colour splits and pause markers unchanged).
- **TK4 (DONE)** `updateKaraokeForChunk` wired into `renderLyrics`. Live: play, seek back, seek forward, pause; the lit set
  must equal the clock-derived set on every sample.
- **TK5 (DONE)** Resize + export checks (reapply lit state after `rebuildForResize`; ~5 exported frames vs known chunks).
- **TK6 (optional)** Character-step wipe for long syllables; decide on ad-lib boxes.

## Build log

- **TK1** `core/line_timing.py`: `timingText`, `tapKey`, `timed` moved out of the API (it keeps them as static
  aliases, so every caller and test is unchanged; the old file had `_timingText` defined twice, now once). New
  `timedLyric`, `timeSong(group, song, entries, labels=None)` (one `resolveAllSpans`, skips ad-libs / non-ja-ko /
  unspanned), `wordStarts`, `litWords(timing, chunk)`. Tests: `core/test_line_timing.py`.
- **TK2** `LyricBox.karaokeSpan` / `karaokeTiming`, filled by `attachKaraokeTiming` at the end of
  `loadLyricsFromFile` (`gui/audio_tester.py`). Timing comes from the SAVED labels file, so it is recomputed on song
  load only (answers the "unsaved label edits" decision for now). No drawing change. Live check on Doughnut: 26 of 28
  entries timed, saved syllable takes applied (`tapStatus` ok), lit set grows monotonically with the chunk.
- **Follow-up (2026-10-04)** All languages are timed now (English/other = space-split, same as Korean); the Japanese/Korean
  gate is gone. A lyric with no take of its own borrows the take of another lyric with identical text (different
  member), shifted by the difference of the two span starts (`line_timing._borrowTake`, `tapBorrowedFrom` in the result).
  Own takes always win; only exact-word-match takes are borrowed (no diff-remap). Applies to the flashcard API too.
  Live: Film out 5, Breakthrough 5, Stay Gold 4, Funny Valentine 4 lines borrowed from a sibling's take.
- **Matching loosened** Borrowing ignores case, punctuation and spacing (`line_timing._plain`); the peer's own words are
  re-derived and its take read against them, and it is only used when the words match one for one after folding.
- **English text source** An English card keeps its lyric in `english` (`korean` is empty), so `line_timing.rawLyric`
  picks the sung field by language; before this, English cards in timeSong/borrowing saw empty text.
- **TK3** `LyricBox._createKaraokeText` (called from `_createColorCodedText(karaoke=True)` for the sung line: `korean`
  for ja/ko, `english` for English cards) draws one item per word and per gap, placed by `font.measure(prefix)`,
  colour split at `|` kept. Falls back to the old drawing when the timing pieces do not reassemble to the text.
  `paintKaraoke(litWords)` recolours (None = all lit = today's look; dim = member colour blended 65% to white).
  Live check (Tk harness, 151 real cards from Doughnut/Stay Gold/Better/Funny Valentine): every card draws tokens,
  concatenated text identical to the old drawing, width diff 0 px, height diff 0.
- **TK4** `LyricBox.updateKaraokeForChunk(chunk)`, called from `renderLyrics` right after `setPosition`
  (`gui/audio_tester.py`). Sorted word starts + `bisect` give the lit count; forward moves recolour only the newly
  started words, a backward move or first paint repaints the box. Pure function of the chunk. Fresh items
  (`createLyricDisplay`, so also `rebuildForResize`) reset `_litCount`, so the next frame repaints them (TK5 only
  needs to confirm that). Live check (Tk harness, 151 cards, 13,739 chunk samples incl. random seeks and chunks
  outside the span): painted lit set == `litWords(timing, chunk)` every time. NOT yet watched in the running app
  with real audio (play / seek / pause).
- **Tap along from Tk (2026-10-04)** English (and any) lyric lines have no flashcard, so the flashcard window's tap
  dialog is now reachable per lyric: right-click a lyric box (or "Tap / Edit Timing" in the Lyrics list) ->
  `LyricBox`'s id -> `VoiceDetectionApp.openTapAlongForLyric` resolves the span from the saved files and calls
  `vocab_review_launcher.openTapAlongWindow`, which starts `gui.vocab_review_web_main --tap <request.json>` (own
  window titled "Tap Along", owned by the Tk window). The page sees `getStartupRequest()`, enters `tapOnly` mode (study UI
  hidden by CSS, `currentOccurrenceDetail()` returns the lyric instead of a card) and opens the dialog; closing it
  closes the window. On close Tk reloads that lyric's text from the lyrics file (the pause editor writes it) and
  recomputes karaoke timing. Checked: window opens for an English line (TWICE Better, "I want you now, ...") with
  one chip per word, request file consumed. Taps/nudges/save use the same API as before, so takes land in the
  usual `taps/<song>_taps.json`.
- **TK5** `rebuildForResize` now repaints the karaoke state immediately from the last painted chunk
  (`_lastKaraokeChunk`), so a resize while paused no longer shows every word lit. Live (Tk harness): 168 resize
  checks on Doughnut (rebuild at 1.3x scale and back, at 3 chunks per card) all match `litWords`; 5 frames captured
  with the exporter's own `captureWindowClientRGBA` (PrintWindow) at known chunks: the lit/dim pixels of every
  on-canvas word agree with the clock (9/9 each frame). FOUND + FIXED: video export called
  `VoiceDetectionApp.resetLyricsToChunkStart`, which did not exist (in HEAD too), so every export would die with an
  AttributeError at its first frame; added it as the same reset as `resetLyricsToChunk`. A full export run was not done.
- **TK6 part 1** `line_timing.karaokeUnits(timing)` -> (segments, unit start chunks): a kana-only word becomes one unit
  per syllable when its syllable labels account for its characters one for one (katakana folded, a ー label = the long
  vowel kana: そう = そ+ー); every other word (kanji, Latin, Hangul, mismatched kana like ときは read とき+わ) stays one
  unit at its start; gaps always lit. `LyricBox` tokens carry `unit` (was `word`), `updateKaraokeForChunk` bisects the
  unit starts. Needs a syllable take for syllable times (a card with only a word take, or none, lights whole words).
  Real data (4 songs): 69 kana words split, 1 fell back (ときは), 42 had no syllable timing. Harness re-run: 151
  cards / 13,739 samples / 168 resize checks / 5 pixel frames all agree.
- **TK6 part 2** `line_timing._stepped`: a multi-character unit held >= `STEP_MIN_CHUNKS` (8 = 320 ms) lights character by
  character, char k at start + k/n of the unit's duration (end = syllable/word `endChunk`); trailing punctuation stays
  with the last letter. Applies to Latin words, kanji runs of 2+ (瞬間), Hangul words, and to estimated lines too (a
  line with no take steps over estimated times). Also: kanji words now split into kanji runs + kana syllables (浮|か|び|
  上|が|る), は/へ/を may be sung わ/え/お. Checked with the same harness (151 cards, 13,739 samples, 168 resizes, pixel
  frames 29/29) plus a 6-frame capture showing Mind and 幸せと切なさが filling letter by letter.

## Decisions to make before building

- Do ad-lib boxes get karaoke? (Open since the original plan.)
- Default state when a card has no take and no timing (all lit, all dim, or no karaoke)? Suggest: all dim until its
  estimate says otherwise, same as the web's `est` look.
- Karaoke toggle in the Tk UI (and whether it is baked into video export).
- Labels in memory may hold unsaved edits (marker drags) while the flashcard reads saved files; decide whether
  timing is recomputed on label edit or only on song load.

## Shared-code rule

Timing math stays in `core/karaoke_timing.py`; file/take lookup in `core/line_timing.py`. Neither surface re-implements
weights, row assignment, or take merging.
