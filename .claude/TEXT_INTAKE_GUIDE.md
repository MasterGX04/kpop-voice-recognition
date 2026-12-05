# "Add text" - feature guide (read this first when a bug is reported)

Paste Japanese from a magazine, manga, book or web page into the flashcard app (Mode: **Add text**). It shows which words you already
have, finds the people's names, turns the new words into flashcards that have no audio, and lets you practise translating the text.
Plan / history / decisions: `.claude/TEXT_INTAKE_PLAN.md`. Status as of 2026-10-23: M1-M6 built; per-bubble splitting, editable lemma
and editing/deleting a saved sentence are not built.

## 1. Words we use (so a bug report is unambiguous)

| Term | Meaning |
|---|---|
| **text** | what you paste (one sentence, a manga bubble, several lines). It is stored and graded as ONE unit. |
| **source** | the Source box: "Manga: Persona vol 1", "Magazine Oct 2026". Free text. Becomes the occurrence's "song". |
| **Reading group** | the occurrence group `"Reading"` (`vocab_store_ja.READING_GROUP`); songs use their artist as group. |
| **word** | an ordinary vocabulary item the parser found (not a name, not a suffix). One per lemma. |
| **new / in deck** | status of a word: `new` = no card yet; `known` / `learning` / `queued` = it has a card (see `core/known_vocab.py`). |
| **Add / Skip card / I know it** | the dropdown on each NEW word. Skip = card is created but **suspended**; I know it = seeded as known. |
| **suffix** | さん, ちゃん, 君(くん) ... never a card. |
| **name** | a person's name or handle. Never a word card unless you tick **reading card**. |
| **guess / saved** | a name's reading is a *guess* (tagger or JMnedict) until you save it; *saved* = in **My names**. |
| **cut / split** | where a full name divides surname \| given name (名井 \| 南). Chosen in the row's split picker, stored in `name_ja.split`. |
| **chip** | a clickable candidate reading under a name half. Order = the **ranking**; tooltip = *why*. |
| **Name lookup** | the panel that searches by reading (romaji/hiragana) or by written name. |
| **lemma** | dictionary form the card is stored under (ひとしずく -> 一雫, まま -> 侭 on purpose). |
| **occurrence** | a sentence a word was seen in (`vocab_occurrence_ja`); a card can have lyric and Reading occurrences. |
| **reading card** | optional card for a name (lemma = the name, reading = what you confirmed, meaning = your note). |

## 2. The screen, top to bottom

1. **Mode: Add text** (4th radio next to Study / Browse / Triage). Japanese only.
2. **Source** box + **paste box** + **Parse** (Ctrl+Enter also parses).
3. Yellow **notes**: variant kanji fixed (晚 U+665A -> 晩 U+6669 - they look identical, hence the code points).
4. **Names (N)**: one row per name: Remember tick | name (shows the cut) | split picker | reading box (romaji ok) | note | tag
   ("guess: tagger / written before さん / best guess from JMnedict - check it", "saved", "added by you", "typed by you") | reading card tick.
   Under it the **chips** for the surname half and the given half, a **filter** box (romaji/hiragana), then **Missing one?** (add a name the
   parser missed: written form + reading; leave the reading empty to take JMnedict's best).
5. **New words (N)**: lemma (surface), reading, Add/Skip/I know it, meaning ("no meaning found" in orange), category.
6. **Already in your deck**, **Suffixes and other proper nouns (not added)**.
7. **Grammar breakdown** of the whole text (same chunks as a card's Grammar panel).
8. **Translation quiz**: type English, Grade (Gemini). Attempts are listed under it.
9. **Save sentence and add N new words**, then a green summary line.
10. Below: **Name lookup** panel, **My names (N)** list (edit reading + Save, Delete).

## 3. What Save does (`core/text_store.addSentence`)

For every ordinary word: create the card if its lemma is new (else just attach the sentence), store the sentence as an occurrence
(group Reading, song = source, `lyric_id` = hash of the text, no audio chunks). Skip -> suspend; I know it -> `markKnown`. Ticked names ->
`name_ja` (with the cut); with **reading card** -> a card, unless a WORD card already uses that spelling (南 stays みなみ). Names are
treated as names in this same parse, so a name the tagger shreds (高巻杏 -> 高/巻/杏) makes no stray word cards. Saving the same text twice
adds nothing. Later, a lyric containing a word that has a Reading card just attaches (`core/vocab_sync` upserts by lemma) and
`getOccurrences` lists song lines before Reading lines, so the lyric becomes the line the card shows.

## 4. Code map

| File | Job |
|---|---|
| `core/text_intake.py` | `parseSentence`: normalise variant kanji, find names (`_findNames`), words, kinds, statuses, chunks. **CLI: `python -X utf8 -m core.text_intake "text"`** prints everything. |
| `core/expressions.py` | **expression merge** (2026-11-04): 2-4 touching tokens that spell one JMdict word become ONE word (たった今, 今にも, もう直ぐ, これから, 気になる). `mergeAt` (guards in `_mergeable`), `findExpression`, `chooseSpelling` (kana -> kanji), `lookupMeaningByReading` (もう / さっき meanings). **CLI: `python -X utf8 -m core.expressions "もうすぐ"`** |
| `core/lemma_overrides.py` | **spelling rules** (2026-11-04): table `lemma_override_ja` {the lemma the TAGGER gave -> the lemma to use instead; column still named `kana`}. `parseSentence(overrides=)` applies a rule only when the lemma matches EXACTLY and the text was typed in kana (a rule on 突き never touches 付き or 月; 然り never touches 叱る); word comes back with `overriddenFrom`; `text_intake._forceLemma` re-looks-up meaning / category / pinyin for the chosen spelling. UI on a New words row typed in kana: **use kana**, **spelling...** (inline list from `expressions.spellingOptions`: kana first, then every JMdict spelling of that sound with ITS OWN meaning; main readings before old second readings like 机=つき; rare spellings dimmed), **back to X**; **Kana rules (N)** panel under My names. API `lemmaOptions / saveLemmaOverride / listLemmaOverrides / deleteLemmaOverride`. Repro: `scripts/drive_add_text.py --text "つき" --pick 月` (or `--click-kana`; use `--wait 15`, a re-parse takes seconds). The kana row of the list shows a meaning only when one word is meant (kana-only entry, "usually kana" entry with an everyday spelling, or a sound with a single entry) - a guess there is how とうとう became 等々 |
| `core/text_store.py` | `addSentence`: the Save logic above; `sentenceId`. |
| `core/names.py` | the saved-names table API (`loadNames/listNames/saveName/deleteName`). |
| `core/name_readings.py` | JMnedict ranking: `candidates`, `splits`, `searchByReading`, `explainedShare`, `TAGGER_BONUS`. |
| `core/romaji.py` | romaji -> hiragana (`romajiToHiragana`, `toHiraganaQuery`). |
| `core/japanese_utils.py` | `isHonorificKun` (君 = くん only after a name token), 晚->晩 in `_VARIANT_KANJI`. |
| `core/gemini_client.py` | `buildGradePrompt` has a "Reading" variant (prose, not lyrics). |
| `gui/vocab_review_api.py` | `parseText`, `addText`, `gradeText`, `getTextTranslationHistory`, `lookupName`, `searchNames`, `kanaFromRomaji`, `listNames/saveName/deleteName`. |
| `gui/web/vocab_review/app.js` | `parseAddText`, `renderAddTextResult`, `buildNameRow`, `buildAddTextNames`, `saveAddText`, `runNameLookup`, `loadMyNames`, `buildAddTextQuiz`. (search "Add text".) |
| `gui/web/vocab_review/index.html`, `style.css` | `#addTextPanel`, `.add-text-*`, `.name-*` |
| `gui/vocab_review_web_main.py` | `os._exit(0)` after shutdown (pythonnet hang) |

Data: `data/jmdict/kana.json` (`kanaOnly` = JMdict entries with no kanji spelling, `usuallyKana` = entries tagged uk; `build_kana.py`, source JMdict_e not committed), `data/jmdict/index.json` + `priority.json`; `data/vocab_srs.db` tables `name_ja` (surface, reading, note, split) + the usual `vocab_ja/srs_card_ja/vocab_occurrence_ja/
translation_attempt`; `data/jmnedict/names.sqlite` (+ `build_index.py`, NOTICE.md); `data/kanjidic2/nanori.json` (+ `build_nanori.py`).

## 5. Reproducing a bug

1. **Parser only (no window, read-only):** `venv/Scripts/python.exe -X utf8 -m core.text_intake "<the text>"`.
2. **The real screen on a COPY of the DB, with a screenshot:**
   `venv/Scripts/python.exe -I -X utf8 scripts/drive_add_text.py --text "<text>" --source "Manga: X" [--save]` (prints NAMES / NEW WORDS /
   IN DECK and the screenshot path; plays no audio; exits by itself).
3. **Tests:** `venv/Scripts/python.exe -m unittest core.test_text_intake core.test_text_store core.test_names core.test_name_readings
   core.test_romaji core.test_vocab_review_api` (use the venv - the system python lacks `fsrs`). A test named after the bug goes in the file
   next to the code, with the scenario in its docstring (project convention).

**What to tell me:** the exact text (paste it), the Source, what you expected vs saw, and which part of the screen (use the names in
section 1/2). The CLI output for that text is the fastest thing to attach.

## 6. Symptom -> likely cause -> where to look

| Symptom | Likely cause | Look at |
|---|---|---|
| A name shows up as new word cards (or half a name does) | tagger shredded it (高巻杏 -> 高/巻/杏) | use **Missing one?**; `text_intake._findNames` |
| A normal word was taken as a name | honorific rule (run before さん starting with a proper noun / junk), or a lone tagger "person" token | `_findNames` passes 2-3; untick Remember |
| 君 reads くん / きみ wrongly | 君 is くん only right after a name token | `japanese_utils.isHonorificKun` |
| A name's reading is wrong | it is a *guess*; JMnedict has no frequency data | `name_readings.candidates`; chips / search; `TAGGER_BONUS` |
| Wrong surname \| given cut | cut scoring | `name_readings.splits`; pick another cut in the picker |
| "no meaning found" on a word | JMdict has no entry for that lemma/reading | `kanji_reference.lookupJapaneseMeaning`; Edit Meaning on the card |
| Expression not merged (parts show as separate cards) | not a JMdict entry as typed, or a guard in `expressions._mergeable` refused (inflected verb at the end, ends in は/が/を, noun + particle, honorific, お/ご prefix) | `python -m core.expressions`; `_mergeable` |
| Two words wrongly glued (上に, 来た, しまった) | a JMdict phrase that is really grammar | add the case to `_mergeable` + a test |
| Kana expression stayed kana (いつも) or went to a rare kanji | `chooseSpelling`: kana that is more frequent stays kana; old pronoun kanji (何時 其 此) are never used; homophones (どうか) are never converted | `expressions.chooseSpelling`, `_RARE_PRONOUN_KANJI` |
| Kana word has the wrong meaning after "use kana" (とうとう = "et cetera") | meaning is looked up by reading; homophones compete | `expressions.lookupMeaningByReading` (kana-only, then JMdict "usually kana" entries in `kana.json`, then rank) |
| Weird lemma (侭, 一雫, 御洒落) | intended (kana -> kanji lemma) | user decision, not a bug |
| Text typed with Chinese 晚 not read | normalisation list | `japanese_utils._VARIANT_KANJI` |
| Card from a pasted text shows Play / audio buttons | null-audio handling | `app.js renderOccurrenceRow`, `showReadingQuiz` |
| Name lookup says dictionary not built | `data/jmnedict/names.sqlite` missing | `data/jmnedict/build_index.py` |
| Translation quiz error | Gemini key / network | `gemini_client`, `.env` GEMINI_API_KEY |
| Window process lingers after closing | pythonnet teardown | `vocab_review_web_main.py` (`os._exit`) |

Expression merge rules in one place: longest run (max 4 tokens) wins; the merged card is `new` even if its parts are known; the parts
are NOT also listed as words; names and honorific 君 are never merged; only dictionary forms merge (食べてしまった is not looked up);
a kana run converts to kanji only when exactly one JMdict entry has that reading, the spelling is common-tagged or all N2-or-easier kanji,
and the learner has no card under another spelling (此の頃 stays 此の頃). JLPT-listed words may end in a particle (これから, それで).
Not built: inflected expressions (気になります), grammar patterns as cards (～そうだ, ～ところだ), a seeded N4 expression list.
Test set: every N4 word in `data/jlpt/levels.json` through `parseSentence` (60 yield no word - katakana loans and light verbs, existing behaviour).

## 7. Decisions that are settled (do not re-litigate)

Add ALL new words by default; Skip = suspend; kana->kanji lemmas on purpose; reading-only cards, no audio; translation quiz uses the
Gemini grader; names are not word cards; **the lyric side does not use the names list**; JMnedict only ranks, the learner picks; tests
that play audio must really play it and must shut it down (see memory: feedback_actually_run_the_gui).
