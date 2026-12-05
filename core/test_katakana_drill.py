import random
import unittest

from core import katakana_drill as kd


class CanonTests(unittest.TestCase):
    def test_romanisation_systems_and_long_vowels_compare_equal(self):
        for a, b in [("shi", "si"), ("tsu", "tu"), ("kōhī", "kohi"), ("tōkyō", "toukyou"), ("chikkin", "tikkin"),
                     ("jan", "zyan"), ("fune", "hune")]:
            self.assertEqual(kd.canon(a), kd.canon(b), (a, b))

    def test_look_alikes_stay_different(self):
        self.assertFalse(kd.isCorrect("shi", "tsu"))
        self.assertFalse(kd.isCorrect("so", "n"))
        self.assertFalse(kd.isCorrect("shi", ""))


class QuestionTests(unittest.TestCase):
    def test_char_answers_are_romaji_of_the_char(self):
        self.assertTrue(kd.isCorrect(kd.romajiOf("シ"), "shi"))
        self.assertTrue(kd.isCorrect(kd.romajiOf("ツ"), "tsu"))
        self.assertTrue(kd.isCorrect(kd.romajiOf("ン"), "n"))

    def test_word_question_is_katakana_of_the_reading(self):
        q = kd.wordQuestion([{"lemma": "珈琲", "reading": "こーひー"}], random.Random(1))
        self.assertEqual(q["prompt"], "コーヒー")
        self.assertTrue(kd.isCorrect(q["answer"], "kohi"))

    def test_char_mode_always_asks_a_single_character(self):
        rng = random.Random(3)
        for _ in range(30):
            self.assertEqual(len(kd.buildQuestion([], "chars", rng)["prompt"]), 1)

    def test_lookalike_note_lists_the_others(self):
        self.assertIn("ツ tsu", kd._lookalikeNote("シ", "シツソン"))

    def test_katakana_choices_keep_the_answer_index(self):
        q = {"answerIndex": 1, "choices": [{"text": "きょう", "correct": False}, {"text": "かのじょ", "correct": True}]}
        out = kd.toKatakanaChoices(q)
        self.assertEqual([c["text"] for c in out["choices"]], ["キョウ", "カノジョ"])
        self.assertEqual(out["answerIndex"], 1)


if __name__ == "__main__":
    unittest.main()
