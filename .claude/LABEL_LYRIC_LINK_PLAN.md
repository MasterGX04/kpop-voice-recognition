# Label <-> Lyric link UX plan (timeline label lanes)

Decisions (user, 2026-10-22):
- Surface: timeline label lanes (`gui/label_lanes.py`), not the Add Labels menu.
- Hover: tooltip with lyric text preview.
- Double-click: linked -> edit lyric; unlinked -> add lyric prefilled (same as "Add Lyrics" button: `startChunk = label.start - LYRIC_LEAD_CHUNKS`, `linkedLabel = {member,start,end}`).
- Delete: confirm with 3 choices: delete label only (lyric orphaned) / delete label AND lyric / cancel.

## Existing pieces (do not rebuild)
- Link = `lyric.linkedLabel` snapshot `{member,startChunk,endChunk}` (gui/lyrics_editor.py). Resolved by `core.label_runs._resolveAnchor` / `findLabelIndexBySpan`; broken ones by `findBrokenLinks`.
- Lyric editor list already shows "Linked line ... not found (moved or deleted)" = the orphan state (lyrics_editor.py ~1148).
- `resyncLinkedLyrics` keeps links alive when a label is dragged.
- Add/edit entry points: `lyricsEditor.openLyricsEditor(mode="edit", existingLyricId=...)` and `addLyricBox(startChunk, memberName, linkedLabel)`.
- Label delete today: `audio_tester.deleteSelectedMarker` -> `deleteLabelAndMarkers` (Delete/Backspace key) and `add_labels_menu.deleteLabel` (menu). Neither touches lyrics.

## Gaps
- Lane bars are plain rectangles tagged `label_bar`; no bar -> label identity, no bindings. Bars are cleared and redrawn on each `drawSection`.
- No label -> lyrics lookup. One label can have several lyrics (BTS split cards share a row; ad-libs; `||` voice split).

## Milestones (each testable by itself)
M1. Core lookup (pure, unit-tested): `core/label_lyric_link.py`
    `lyricsForLabel(labels, lyricEntries, labelRow) -> [lyric]` using the same exact-then-unique-span match as `_resolveAnchor`; `previewText(lyric, maxLen)`.
    Test with `core/test_label_lyric_link.py` incl. split cards, duet-credit mismatch, no match.
M2. Lane hit-testing: `LabelLaneRenderer` records `rectId -> labelRow` at draw time and exposes `tag_bind` hooks (`<Enter>/<Motion>/<Leave>`, `<Double-Button-1>`) via callbacks passed in from audio_tester. Check conflicts with existing canvas click/drag bindings first.
M3. Hover tooltip: reuse `LabelOverlayController._show/_move/_hide` style. Text = singer-colored preview of each linked lyric (first line, truncated); "No lyric linked" when none. Live check via GUI screenshot.
M4. Double-click: linked -> `openLyricsEditor(mode="edit", existingLyricId=...)` (if several lyrics, pick first by startChunk, or small chooser); unlinked -> `addLyricBox(...)` prefilled.
M5. Delete flow: one shared `confirmAndDeleteLabel(label)` used by BOTH the Delete key path and the menu path. Dialog with 3 buttons showing the lyric preview ("The lyric "..." will be orphaned"). Label-only = current behavior. Label+lyric = also remove the lyric (needs lyricsEditor delete API + undo story). No linked lyric -> no dialog change (or plain confirm?).
M6. Orphan visibility: lane bar / editor list marks orphaned lyrics (existing "not found" text is the baseline).

## Answers to open items (user, 2026-10-22)
- Undo for lyrics wanted: add, edit, delete (and the label+lyric delete as one step). Scoped as M0 below.
- Several lyrics on one label: tooltip lists all; double-click shows a small chooser.
- Lyrics with no `linkedLabel`: INCLUDE inferred ones in tooltip/chooser/orphan-warning, marked "(inferred)" (use `resolveAllSpans`/`inferLyricSpans`), since many lyrics predate linking.
- Label with no lyric: delete stays instant, no dialog.

## M0. Lyric undo/redo (do first; M5 depends on it)
Today: `HistoryManager` (gui/history_manager.py) snapshots only `labels` + unsaved start/end points; Ctrl+Z/Ctrl+Y on the canvas and the Undo/Redo menu call `audio_tester.undo/redo` -> `applyLabelsState`. Lyric add/edit (`_commitLyric`), delete (`deleteLyricEntry`, plus a duplicate pop in the lyrics-menu `onDelete`, whose dialog says "This cannot be undone") and `resyncLinkedLyrics` never push history.

Design: ONE shared stack, so Ctrl+Z reverses whatever you did last, and label+lyric delete is a single step.
- Snapshot gains optional `"lyrics"`: the full list of lyric entries (same dicts as `_entryFromLyricBox`/JSON). `None` = this step did not touch lyrics, so undoing it leaves lyrics alone (keeps label-only snapshots small; history file is rewritten on every push, so no lyrics in every snapshot).
- `undo/redo` capture the CURRENT lyrics into the redo/undo snapshot only when the state being applied carries `"lyrics"`.
- Lyric-touching actions push a snapshot WITH lyrics BEFORE mutating: `_commitLyric` (add + edit; description "add lyric"/"edit lyric"), `deleteLyricEntry`/menu `onDelete`, label-delete-with-lyric, and label drag/keyboard moves that run `resyncLinkedLyrics` (else undoing the move leaves lyric links/startChunks stale).
- `applyLabelsState` restores lyrics when present: rebuild `app.lyrics` LyricBoxes from entries (reuse the load path at audio_tester.py ~3189), write `_lyrics.json`, `rebuildLyricsAnimations`, `attachKaraokeTiming` via `_refreshKaraoke`. Untouched: tap files (`taps/*_taps.json`) are not part of undo.
- Remove the "cannot be undone" wording; keep the confirm dialog on the menu delete.
- Gotchas to verify: undo while the lyric editor window is open; history JSON gets bigger on lyric steps (cap stays 50); old `_history.json` files without `"lyrics"` must still load; redo stack cleared on new action (existing behavior).
- Tests: pure `core`-side helper for snapshot/restore diff if practical, else harness-driven GUI check per feedback_actually_run_the_gui (launch on a DB copy, add/edit/delete lyric, Ctrl+Z/Ctrl+Y, screenshot).

Order: M0 -> M1 -> M2 -> M3 -> M4 -> M5 -> M6.

## Progress log
- 2026-10-22 M0 DONE + verified in the real GUI on IVE/Accendio (backup of its files kept in the session scratchpad; restored afterwards). 25 checks passed: add/edit/delete lyric each undo+redo with the lyrics file byte-identical, lyric-only undo leaves labels file untouched, mixed label/lyric undo order, linked-label keyboard move undo restores lyric link + startChunk, unlinked move stores no lyrics. Touched: gui/history_manager.py (`lyrics` in snapshots, `get_lyrics_callback`), gui/lyrics_editor.py (`snapshotEntries`, `pushLyricUndo`, `restoreEntries`, `hasLinkedLyrics`, `deleteLyricEntry(recordUndo=)`), gui/audio_tester.py (`makeLyricBoxFromEntry`, `_movedLabelSpans`, `_lyricsToSnapshotForMove`, `applyLabelsState` restores lyrics). Driver: scratchpad `drive_gui.py` + `m0_steps.py` (launches app on Accendio with unique title, calls API, PrintWindow screenshot).
- Not covered: the lyric editor window being open during Ctrl+Z (not tried); `_history.json` is write-only today (never loaded at startup), so no old-file compat issue.
- 2026-10-22 M1 DONE: `core/label_lyric_link.py` (`buildLabelLyricIndex`, `lyricsForLabel`, `lyricPreview`; kinds linked/inferred/covered, sorts unsorted live label lists and maps indices back) + `core/test_label_lyric_link.py` (16 tests; run `python -m unittest core.test_label_lyric_link` WITHOUT -I). Real-data scan: 1455/1512 lyrics land on a row, worst song 7 ms, so no cache strictly needed.
- 2026-10-22 M2 DONE: `LabelLaneRenderer.setBarHandlers(enter/move/leave/doubleClick)` (rect only; text + edge triangles are state=disabled so no flicker), wired in audio_tester (`hoveredLaneBar`, `labelIndexForBar`, `onLaneBar*` stubs; double-click only prints for now). Verified in the live GUI on Accendio: hover sets/clears, persists across the bar text, double-click fires once, rebinds after redraw. M3 TODO: hide tooltip when `drawSection` redraws under the pointer (Leave never fires for deleted items).
- 2026-10-22 M3 DONE: `gui/lyric_tooltip.py` (`LyricTooltip`: light tooltip, grey header "Member start-end . secs", one row per lyric = singer name in colour + first line + grey note "(inferred)" / "(part of this card)" / "ad-lib", or "No lyric linked"), wired in audio_tester (`lyricsOnBar`, `onLaneBar*`; hidden on leave and on every `drawSection` via the renderer's new `redraw` callback). Reads the lyrics file on hover (no cache; ~7 ms). Verified live on Accendio + screenshots. Note: at zoom 1 bars are 2-6 px and overlapped by marker arrows, so hover is realistically a zoomed-in feature.
- 2026-10-22 M4 DONE: double-click a lane bar -> `audio_tester.onLaneBarDoubleClick`: no lyric -> `addLyricForBar` (add editor, start = label start - 11, member + link prefilled); one lyric -> `editLyricForBar`; several -> `gui/lyric_chooser.py` `LyricChooser` (pick / "Add new lyric here" / Cancel). An INFERRED lyric (no link or stale link) is linked to the label on Save (`openLyricsEditor(linkedLabel=)` now overrides the lyric's own link in edit mode); LINKED and COVERED lyrics keep their link. Verified live (A edit+link+undo, B add+undo, C chooser pick / add-new) on Accendio; files restored.
- 2026-10-22 M5 DONE: `core.label_lyric_link.orphanedByRemoving` (+6 tests) decides which lyrics a label delete would orphan (hand-linked always; inferred only if no other row picks them up; covered never). `gui/label_delete_dialog.py` `askDeleteLabel` (Delete label only / Delete label and lyric(s) / Cancel, Cancel focused). `audio_tester.askLabelDeleteChoice` / `lyricsForLabelDeleteUndo` / `deleteLyricsWithLabel` used by BOTH delete paths (Delete/Backspace key `deleteSelectedMarker`, and Add Labels menu edit-dialog Delete); label with no dependent lyric deletes instantly as before. "Both" = one undo step (label + lyrics). Verified live on Accendio for key + menu paths (cancel/label only/both/undo/redo); files restored. `deletedLabelIndices` in add_labels_menu is dead code (never filled).
- 2026-10-22 split-gap (X) now keeps links: `performSplitWithGap` relinks lyrics linked to the split label to its FIRST half (or the only half left when the gap starts at the label's start, in which case the lyric's startChunk follows the new label start like any start move), via `resyncLinkedLyrics`; the undo step carries lyrics only when a linked lyric exists. Verified live on Accendio (middle gap, start gap, unlinked label, undo). Unlinked (inferred) lyrics are unaffected: the first half keeps the original start so inference still finds it.
