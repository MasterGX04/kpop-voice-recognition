"""
Tests for core/label_lyric_link.py. Pure functions on small synthetic labels/lyrics (patterns modelled on the real songs,
as in core/test_label_runs.py). Label rows are [member, start, end, isBacking, isAdLib]; a lyric card's startChunk sits
11 chunks before the row it is sung on.

Run with: python -m unittest core.test_label_lyric_link -v
"""

import unittest

from core.label_lyric_link import (buildLabelLyricIndex, lyricsForLabel, lyricPreview, orphanedByRemoving, LINKED, INFERRED,
                                   COVERED)


def row(member, start, end, backing=False, adLib=False):
    return [member, start, end, backing, adLib]


def card(lyricId, member, start, text="la la", link=None, adLib=False, duration=0):
    return {"lyricId": lyricId, "memberName": [member], "language": "English", "english": text, "startChunk": start,
            "linkedLabel": link, "isAdLib": adLib, "adLibDuration": duration}


def link(member, start, end):
    return {"member": member, "startChunk": start, "endChunk": end}


def kinds(matches):
    return [(m["lyricId"], m["kind"]) for m in matches]


class LinkedTests(unittest.TestCase):
    def test_hand_linked_lyric_is_found_on_its_row(self):
        labels = [row("A", 100, 150), row("B", 200, 250)]
        entries = [card("x", "B", 189, link=link("B", 200, 250))]
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 1)), [("x", LINKED)])
        self.assertEqual(lyricsForLabel(labels, entries, 0), [])

    def test_duet_credit_mismatch_uses_the_unique_span(self):
        # the lyric remembers Jimin, the only row with that span is tagged Jungkook (Stay Gold)
        labels = [row("Jungkook", 300, 340)]
        entries = [card("x", "Jimin", 289, link=link("Jimin", 300, 340))]
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 0)), [("x", LINKED)])

    def test_duet_pair_with_identical_spans_picks_the_right_singer(self):
        labels = [row("A", 300, 340), row("B", 300, 340)]
        entries = [card("x", "B", 289, link=link("B", 300, 340))]
        self.assertEqual(lyricsForLabel(labels, entries, 0), [])
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 1)), [("x", LINKED)])

    def test_unsorted_label_list_maps_back_to_the_callers_indices(self):
        labels = [row("B", 200, 250), row("A", 100, 150)]
        entries = [card("x", "A", 89, link=link("A", 100, 150)), card("y", "B", 189, link=link("B", 200, 250))]
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 1)), [("x", LINKED)])
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 0)), [("y", LINKED)])


class InferredTests(unittest.TestCase):
    def test_unlinked_lyric_is_found_by_the_lead_in(self):
        labels = [row("A", 100, 150), row("B", 200, 250)]
        entries = [card("x", "B", 189)]
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 1)), [("x", INFERRED)])

    def test_broken_link_falls_back_to_inference(self):
        # the label was moved after linking: snapshot matches nothing, but the lead-in still lands on the row
        labels = [row("B", 205, 250)]
        entries = [card("x", "B", 194, link=link("B", 200, 250))]
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 0)), [("x", INFERRED)])

    def test_lyric_matching_no_row_is_nowhere(self):
        labels = [row("A", 100, 150)]
        entries = [card("x", "A", 900)]
        self.assertEqual(buildLabelLyricIndex(labels, entries), {})


class CoveredAndSharedTests(unittest.TestCase):
    def test_card_sung_as_several_rows_covers_the_later_rows(self):
        labels = [row("A", 100, 130), row("A", 140, 170), row("A", 180, 200), row("A", 400, 430)]
        entries = [card("x", "A", 89, link=link("A", 100, 130)), card("z", "A", 389, link=link("A", 400, 430))]
        index = buildLabelLyricIndex(labels, entries)
        self.assertEqual(kinds(index[0]), [("x", LINKED)])
        self.assertEqual(kinds(index[1]), [("x", COVERED)])
        self.assertEqual(kinds(index[2]), [("x", COVERED)])
        self.assertEqual(kinds(index[3]), [("z", LINKED)])

    def test_later_rows_of_a_card_are_continuations_but_a_card_inside_a_long_row_is_not(self):
        labels = [row("A", 100, 130), row("A", 140, 170), row("B", 100, 400)]
        entries = [card("x", "A", 89, link=link("A", 100, 130)), card("in", "B", 249), card("first", "B", 89)]
        index = buildLabelLyricIndex(labels, entries)
        self.assertEqual([m["continuation"] for m in index[0]], [False])
        self.assertEqual([m["continuation"] for m in index[1]], [True])
        self.assertEqual([(m["lyricId"], m["continuation"]) for m in index[2]], [("first", False), ("in", False)])

    def test_a_new_card_on_a_continuation_row_ends_the_earlier_one_there(self):
        labels = [row("A", 100, 130), row("A", 140, 170)]
        entries = [card("x", "A", 89, link=link("A", 100, 130)), card("y", "A", 129, link=link("A", 140, 170))]
        index = buildLabelLyricIndex(labels, entries)
        self.assertEqual(kinds(index[1]), [("y", LINKED)])

    def test_several_cards_sharing_one_long_row_are_all_listed_in_time_order(self):
        labels = [row("A", 100, 400)]
        entries = [card("late", "A", 249), card("first", "A", 89), card("mid", "A", 169)]
        found = lyricsForLabel(labels, entries, 0)
        self.assertEqual([m["lyricId"] for m in found], ["first", "mid", "late"])
        self.assertEqual(found[0]["kind"], INFERRED)

    def test_other_singers_rows_are_not_covered(self):
        labels = [row("A", 100, 130), row("B", 105, 125)]
        entries = [card("x", "A", 89)]
        self.assertEqual(lyricsForLabel(labels, entries, 1), [])

    def test_ad_lib_card_covers_ad_lib_rows_only(self):
        labels = [row("A", 100, 200), row("A", 120, 140, adLib=True)]
        entries = [card("ad", "A", 120, adLib=True, duration=30)]
        index = buildLabelLyricIndex(labels, entries)
        self.assertEqual(kinds(index[1]), [("ad", COVERED)])
        self.assertNotIn(0, index)

    def test_a_lyric_is_reported_once_per_row_under_its_strongest_kind(self):
        labels = [row("A", 100, 150)]
        entries = [card("x", "A", 89, link=link("A", 100, 150))]
        self.assertEqual(kinds(lyricsForLabel(labels, entries, 0)), [("x", LINKED)])


class OrphanedByRemovingTests(unittest.TestCase):
    def ids(self, labels, entries, index):
        return [m["lyricId"] for m in orphanedByRemoving(labels, entries, index)]

    def test_linked_lyric_is_orphaned(self):
        labels = [row("A", 100, 150)]
        entries = [card("x", "A", 89, link=link("A", 100, 150))]
        self.assertEqual(self.ids(labels, entries, 0), ["x"])

    def test_inferred_lyric_is_orphaned_when_no_other_row_takes_it(self):
        labels = [row("A", 100, 150)]
        self.assertEqual(self.ids(labels, [card("x", "A", 89)], 0), ["x"])

    def test_inferred_lyric_picked_up_by_a_twin_row_is_not_orphaned(self):
        labels = [row("A", 100, 150), row("A", 100, 150)]
        self.assertEqual(self.ids(labels, [card("x", "A", 89)], 0), [])

    def test_covered_cards_are_not_orphaned_by_a_later_row(self):
        labels = [row("A", 100, 130), row("A", 140, 170)]
        entries = [card("x", "A", 89, link=link("A", 100, 130))]
        self.assertEqual(self.ids(labels, entries, 1), [])
        self.assertEqual(self.ids(labels, entries, 0), ["x"])

    def test_shared_row_orphans_every_card_on_it(self):
        labels = [row("A", 100, 400)]
        entries = [card("a", "A", 89), card("b", "A", 169)]
        self.assertEqual(sorted(self.ids(labels, entries, 0)), ["a", "b"])

    def test_row_without_lyrics(self):
        self.assertEqual(self.ids([row("A", 100, 150)], [], 0), [])


class PreviewTests(unittest.TestCase):
    def test_first_line_with_markers_dropped(self):
        entry = {"language": "Korean", "korean": "고백할 게|있어\n두번째 줄", "english": "x"}
        self.assertEqual(lyricPreview(entry), "고백할 게있어")

    def test_english_card_uses_english(self):
        self.assertEqual(lyricPreview({"language": "English", "english": "Now changing"}), "Now changing")

    def test_long_line_is_cut_with_an_ellipsis(self):
        out = lyricPreview({"language": "English", "english": "word " * 30}, maxChars=20)
        self.assertEqual(len(out), 20)
        self.assertTrue(out.endswith("…"))

    def test_empty_card(self):
        self.assertEqual(lyricPreview({"language": "English"}), "")


if __name__ == "__main__":
    unittest.main()
