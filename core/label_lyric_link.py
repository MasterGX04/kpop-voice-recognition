"""
Which lyric cards belong to which label row - for the label-lane hover tooltip, double-click and delete warning
(see .claude/LABEL_LYRIC_LINK_PLAN.md).

A lyric <-> label link is never stored on the label. It lives on the lyric as `linkedLabel` (a snapshot of one row), and
songs labelled before that existed have no snapshot at all, so this module answers "who sits on this row?" from the
resolvers in core.label_runs rather than from a stored pointer. A row can have several answers (BTS-style split cards
share one row), and each says HOW it was found:

    LINKED    the lyric's `linkedLabel` snapshot resolves to this row (hand-linked)
    INFERRED  no usable link; the lyric's startChunk + lead-in lands on this row (core.label_runs._inferAnchors)
    COVERED   the lyric's resolved audio span runs over this row without it being the lyric's anchor row (a card sung
              as several rows, or a long row several cards sit inside)

Rows are identified by their index in the `labels` list the caller passes (the app's live list, which may not be sorted;
the resolvers need chronological order, so it is sorted here and the indices mapped back).
"""

from core.label_runs import (_resolveAnchor, _inferAnchors, _detectLead, _memberMatches, _asMemberList, _isAdLibRow,
                             resolveAllSpans)
from core.line_timing import rawLyric
from core.lyric_text import stripAll

LINKED = "linked"
INFERRED = "inferred"
COVERED = "covered"


def buildLabelLyricIndex(labels: list, entries: list) -> dict:
    """{labelIndex: [{"entryIndex", "lyricId", "kind"}, ...]} for every row that has at least one lyric, lyrics in
    chronological order. `entryIndex` is the lyric's position in `entries` (lyrics-file order). Rows with no lyric are
    absent. A lyric is reported once per row, under its strongest kind (linked > inferred > covered). `continuation` is
    True for a COVERED card that began on an EARLIER row and merely runs on over this one (the later rows of a pause-split
    singer): that row is not the card's to edit, a new card there starts a new part instead."""
    order = sorted((i for i, row in enumerate(labels) if len(row) >= 3), key=lambda i: labels[i][1])
    rows = [labels[i] for i in order]
    found = {}   # (sortedRowIndex, entryIndex) -> kind
    starts = {}  # (sortedRowIndex, entryIndex) -> the covering card's resolved span start

    resolved = set()
    for entryIndex, entry in enumerate(entries):
        linked = entry.get("linkedLabel")
        if not linked or linked.get("startChunk") is None:
            continue
        rowIndex, _ = _resolveAnchor(rows, linked.get("member"), linked.get("startChunk"), linked.get("endChunk"))
        if rowIndex is not None:
            resolved.add(entryIndex)
            found[(rowIndex, entryIndex)] = LINKED

    _, anchors = _inferAnchors(rows, entries, _detectLead(rows, entries))
    for _, entryIndex, _, rowIndex in anchors:
        if entryIndex not in resolved:
            found[(rowIndex, entryIndex)] = INFERRED

    for entryIndex, (start, end) in resolveAllSpans(rows, entries).items():
        if end is None:
            continue
        entry = entries[entryIndex]
        members = _asMemberList(entry.get("memberName"))
        adLib = bool(entry.get("isAdLib"))
        for rowIndex, row in enumerate(rows):
            if start <= row[1] < end and _isAdLibRow(row) == adLib and _memberMatches(members, row[0]):
                found.setdefault((rowIndex, entryIndex), COVERED)
                starts[(rowIndex, entryIndex)] = start

    index = {}
    for (rowIndex, entryIndex), kind in found.items():
        index.setdefault(order[rowIndex], []).append(
            {"entryIndex": entryIndex, "lyricId": entries[entryIndex].get("lyricId"), "kind": kind,
             "continuation": kind == COVERED and starts[(rowIndex, entryIndex)] < rows[rowIndex][1]})
    for matches in index.values():
        matches.sort(key=lambda m: (entries[m["entryIndex"]].get("startChunk") or 0, m["entryIndex"]))
    return index


def lyricsForLabel(labels: list, entries: list, labelIndex: int) -> list:
    """The lyrics sitting on one label row (see buildLabelLyricIndex); [] when it has none. Build the index once and
    look rows up in it when asking about many rows."""
    return buildLabelLyricIndex(labels, entries).get(labelIndex, [])


def lyricPreview(entry: dict, maxChars: int = 48) -> str:
    """One short line of the card's sung text (first non-empty line, pause/reading markers dropped) for a tooltip or a
    dialog."""
    lines = [line.strip() for line in stripAll(rawLyric(entry)).splitlines()]
    line = next((l for l in lines if l), "")
    return line if len(line) <= maxChars else line[:maxChars - 1].rstrip() + "…"


def orphanedByRemoving(labels: list, entries: list, labelIndex: int) -> list:
    """The lyrics that would be left without their label if row `labelIndex` were deleted: [{"entryIndex", "lyricId",
    "kind"}]. A hand-linked lyric always loses its link; an inferred one only counts when no other row picks it up.
    Cards that merely run over the row (COVERED) are not affected."""
    anchored = [m for m in buildLabelLyricIndex(labels, entries).get(labelIndex, []) if m["kind"] != COVERED]
    if not anchored:
        return []
    remaining = labels[:labelIndex] + labels[labelIndex + 1:]
    pickedUp = {m["entryIndex"] for ms in buildLabelLyricIndex(remaining, entries).values() for m in ms
                if m["kind"] == INFERRED}
    return [m for m in anchored if m["kind"] == LINKED or m["entryIndex"] not in pickedUp]
