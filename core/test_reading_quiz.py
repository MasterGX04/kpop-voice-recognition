"""Tests for core/reading_quiz.py. Run with: python -m unittest core.test_reading_quiz -v"""

import random
import unittest

from core.reading_quiz import buildReadingChoices


def _build(lemma, reading, seed=1, **kw):
    return buildReadingChoices("Japanese", lemma, reading, rng=random.Random(seed), **kw)


class BuildReadingChoicesTests(unittest.TestCase):
    def test_shape_and_single_correct_answer(self):
        card = _build("生活", "せいかつ")
        self.assertIsNotNone(card)
        self.assertGreaterEqual(len(card["choices"]), 3)
        self.assertEqual(sum(c["correct"] for c in card["choices"]), 1)
        self.assertEqual(card["choices"][card["answerIndex"]]["text"], "せいかつ")
        self.assertEqual(len({c["text"] for c in card["choices"]}), len(card["choices"]))
        self.assertTrue(all(c["why"] for c in card["choices"]))

    def test_other_onyomi_confusion_is_among_the_options_for_some_seed(self):
        seen = set()
        for seed in range(20):
            seen.update(c["text"] for c in _build("生活", "せいかつ", seed)["choices"])
        self.assertIn("しょうかつ", seen)

    def test_katakana_reading_is_normalised_so_script_never_gives_it_away(self):
        card = _build("生活", "セイカツ")
        self.assertEqual(card["choices"][card["answerIndex"]]["text"], "せいかつ")
        for c in card["choices"]:
            self.assertTrue(all(0x3041 <= ord(ch) <= 0x309F for ch in c["text"]), c["text"])

    def test_alternate_real_reading_is_never_offered_as_wrong(self):
        # 日本 is both にほん and にっぽん; it may have too few other confusions to quiz at all, which is fine too
        for seed in range(20):
            card = _build("日本", "にほん", seed)
            if card:
                self.assertNotIn("にっぽん", [c["text"] for c in card["choices"]])

    def test_no_card_when_there_is_nothing_to_confuse(self):
        self.assertIsNone(_build("ふわふわ", "ふわふわ"))                          # no kanji
        self.assertIsNone(buildReadingChoices("Korean", "사랑", "사랑"))              # Japanese only
        self.assertIsNone(_build("生活", ""))                                        # no reading stored
        self.assertIsNone(_build("御", "お"))                                        # too few believable options

    def test_words_with_an_irregular_reading_still_get_options(self):
        # 頑張る (がんばる) is not a sum of per-kanji readings, so there is no per-kanji swap; the options are what a
        # learner would guess by reading each kanji alone and gluing the pieces together
        card = _build("頑張る", "がんばる")
        self.assertIsNotNone(card)
        self.assertEqual(card["choices"][card["answerIndex"]]["text"], "がんばる")
        seen = set()
        for seed in range(20):                     # across seeds the glued guesses do come up
            seen.update(c["text"] for c in _build("頑張る", "がんばる", seed)["choices"])
        self.assertIn("がんちょうる", seen)
        self.assertIn("がんはる", seen)

    def test_word_with_no_other_readings_is_rescued_by_similar_sounds(self):
        card = _build("覚悟", "かくご")
        self.assertIsNotNone(card)
        self.assertGreaterEqual(len(card["choices"]), 3)
        self.assertEqual(card["choices"][card["answerIndex"]]["text"], "かくご")

    def test_seeded_rng_is_reproducible(self):
        self.assertEqual(_build("勉強", "べんきょう", 5), _build("勉強", "べんきょう", 5))


if __name__ == "__main__":
    unittest.main()
