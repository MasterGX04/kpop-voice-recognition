"""Tests for core/number_words.py and digits in the romaji reader / karaoke timing."""

import unittest

from core.japanese_utils import kanjiLineToReading
from core.karaoke_timing import numberSyllables, segmentLine, timeLine
from core.number_words import numberToWords


class NumberWordsTests(unittest.TestCase):
    def test_cardinals(self):
        self.assertEqual([numberToWords(d) for d in ("0", "1", "13", "24", "100", "2024")],
                         ["zero", "one", "thirteen", "twenty-four", "one hundred", "two thousand twenty-four"])

    def test_leading_zero_and_long_runs_are_read_digit_by_digit(self):
        self.assertEqual(numberToWords("007"), "zero zero seven")
        self.assertTrue(numberToWords("5551234567890").startswith("five five five"))

    def test_syllables(self):
        self.assertEqual([numberSyllables(d) for d in ("1", "7", "11", "24")], [1, 2, 3, 3])

    def test_romaji_reads_digits_in_english(self):
        self.assertEqual(kanjiLineToReading("3回 100 people 2人"), "three kai one hundred people two nin")

    def test_sung_digit_is_a_timed_word(self):
        # Aespa "Whiplash": "Day 1 know I been bad" lost its 1, so every word after it was timed a beat early.
        words = [p["text"] for p in segmentLine("Day 1 know", "Korean") if p["isWord"]]
        self.assertEqual(words, ["Day", "1", "know"])
        self.assertEqual(timeLine("Day 1 know", "English", 0, 30, [], None, unit="syllable")["words"], ["Day", "1", "know"])


if __name__ == "__main__":
    unittest.main()
