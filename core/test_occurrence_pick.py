import random
import unittest

from core.occurrence_pick import pickVariant


def _occ(singer, line, start, song="For You", group="BTS"):
    return {"group": group, "song": song, "singers": [singer], "lyricLine": line, "startChunk": start, "endChunk": start + 60}


class PickVariantTests(unittest.TestCase):
    def test_empty_is_none(self):
        self.assertIsNone(pickVariant([]))

    def test_single_occurrence_is_returned(self):
        o = _occ("RM", "a", 1)
        self.assertIs(pickVariant([o]), o)

    def test_same_line_by_different_singers_varies_and_never_leaves_the_set(self):
        occs = [_occ("Jungkook", "chorus", 10), _occ("V", "chorus", 20), _occ("Jin", "chorus", 30), _occ("RM", "verse", 40)]
        seen = {pickVariant(occs, random.Random(i))["singers"][0] for i in range(60)}
        self.assertEqual(seen, {"Jungkook", "V", "Jin"})

    def test_different_lines_or_songs_are_not_swapped_in(self):
        occs = [_occ("Jungkook", "chorus", 10), _occ("V", "other line", 20), _occ("Jin", "chorus", 30, song="Other")]
        for i in range(30):
            self.assertIs(pickVariant(occs, random.Random(i)), occs[0])


if __name__ == "__main__":
    unittest.main()
