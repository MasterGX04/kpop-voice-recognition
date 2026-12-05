"""
Parallel voices ("||", see core.lyric_text): two singers who trade lines so fast their label rows overlap are ONE card,
`Jeongyeon part||Momo part` on every line, each voice timed on its own singer's rows (TWICE "Strawberry Moon").
"""

import unittest

from core.karaoke_timing import timeLine
from core.label_runs import resolveLyricSpans
from core.lyric_text import dropColourBars, stripAll, stripForDisplay

# [member, start, end, isBacking, isAdLib] - Jeongyeon and Momo overlap twice, then Dahyun starts over Momo's last row.
ROWS = [["Chaeyoung", 1566, 1621, False, False], ["Jeongyeon", 1622, 1700, False, False],
        ["Momo", 1684, 1740, False, False], ["Jeongyeon", 1735, 1808, False, False],
        ["Momo", 1797, 1847, False, False], ["Dahyun", 1845, 1951, False, False]]
TEXT = "追いかけたら||夢中でただ夢中で\n逃げるでしょ?||恋はいつでも"
SINGERS = ["Jeongyeon", "Momo"]


class VoiceSplitTest(unittest.TestCase):
    def test_markers(self):
        self.assertEqual(dropColourBars("a|b||c"), "ab||c")
        self.assertEqual(stripAll(TEXT), "追いかけたら夢中でただ夢中で\n逃げるでしょ?恋はいつでも")
        self.assertEqual(stripForDisplay("a||b"), "a|b")          # the Tk box colours it like one colour split

    def test_each_voice_sits_on_its_own_singers_rows(self):
        result = timeLine(TEXT, "Japanese", 1622, 1847, ROWS, SINGERS)
        self.assertEqual(result["voices"], 2)
        self.assertEqual([(a, b) for a, b, _ in result["rows"]], [(1622, 1700), (1735, 1808), (1684, 1740), (1797, 1847)])
        words = {p["text"]: (p["voice"], p["startChunk"]) for p in result["pieces"] if p["isWord"]}
        self.assertEqual(words["追いかけたら"], (0, 1622))
        self.assertEqual(words["逃げるでしょ"], (0, 1735))
        self.assertEqual(words["恋は"], (1, 1797))
        self.assertEqual(words["いつでも"][0], 1)

    def test_pieces_read_line_by_line_and_reassemble_without_the_markers(self):
        result = timeLine(TEXT, "Japanese", 1622, 1847, ROWS, SINGERS)
        self.assertEqual("".join(p["text"] for p in result["pieces"]), stripAll(TEXT))
        self.assertEqual(result["words"], [p["text"] for p in result["pieces"] if p["isWord"]])

    def test_a_tap_lands_on_the_unit_it_was_taken_for(self):
        base = timeLine(TEXT, "Japanese", 1622, 1847, ROWS, SINGERS)
        index = base["words"].index("ただ")                      # a voice-1 word between its row start and end
        tapped = timeLine(TEXT, "Japanese", 1622, 1847, ROWS, SINGERS, anchors={index: 1712})
        ただ = next(p for p in tapped["pieces"] if p.get("text") == "ただ")
        self.assertEqual((ただ["startChunk"], ただ["source"]), (1712, "tapped"))
        self.assertEqual(tapped["slots"][index]["voice"], 1)

    def test_syllable_units_keep_one_global_order(self):
        result = timeLine(TEXT, "Japanese", 1622, 1847, ROWS, SINGERS, unit="syllable")
        self.assertEqual(len(result["words"]), len(result["slots"]))
        self.assertEqual([slot["line"] for slot in result["slots"]], sorted(slot["line"] for slot in result["slots"]))
        self.assertEqual(set(result["rowStarts"].values()), {1622, 1684, 1735, 1797})

    def test_card_span_follows_every_voice_to_its_last_row(self):
        lyrics = [{"lyricId": "a", "memberName": SINGERS, "korean": TEXT,
                   "linkedLabel": {"member": "Jeongyeon", "startChunk": 1622, "endChunk": 1700}},
                  {"lyricId": "b", "memberName": ["Dahyun"], "korean": "x",
                   "linkedLabel": {"member": "Dahyun", "startChunk": 1845, "endChunk": 1951}}]
        self.assertEqual(resolveLyricSpans(ROWS, lyrics)["a"], (1622, 1847))
        self.assertEqual(resolveLyricSpans(ROWS, lyrics[:1])["a"], (1622, 1847))      # the song's last card: ends with the labels
        lyrics[0]["korean"] = TEXT.replace("||", "|")            # a single "|" is the old colour split: no voice walk
        self.assertEqual(resolveLyricSpans(ROWS, lyrics)["a"], (1622, 1808))


if __name__ == "__main__":
    unittest.main()
