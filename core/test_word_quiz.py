"""Tests for core/word_quiz.py and core/false_friends.py. Run with: python -m unittest core.test_word_quiz -v"""

import json
import random
import unittest

from core import false_friends, word_quiz
from core.word_quiz import buildFalseFriendChoices, buildQuestion, buildWordChoices


def _rng(seed=1):
    return random.Random(seed)


class FalseFriendListTests(unittest.TestCase):
    def test_file_is_well_formed(self):
        with open(false_friends._PATH, encoding="utf-8") as f:
            raw = json.load(f)
        self.assertEqual(false_friends.problems(raw), [])
        self.assertGreaterEqual(len(raw), 20)

    def test_every_lemma_is_a_real_japanese_word(self):
        # the Japanese meaning is taken from the learner's card, but a typo'd lemma would never match one
        from core import distractors
        jm = distractors._loadJmdict()
        for lemma in false_friends._load():
            self.assertIn(lemma, jm, lemma)

    def test_lookup(self):
        self.assertEqual(false_friends.get("手紙")["zh"], "toilet paper")
        self.assertIsNone(false_friends.get("存在しない"))

    def test_problems_catches_hand_edit_mistakes(self):
        bad = [{"lemma": "手紙", "zh": "x", "note": "n"}, {"lemma": "手紙", "zh": "y", "note": "n"},
               {"lemma": "勉強", "zh": " ", "note": "n"}, {"zh": "z", "note": "n"}, {"lemma": "湯", "zh": "soup"}]
        found = " | ".join(false_friends.problems(bad))
        self.assertIn("手紙: listed twice", found)
        self.assertIn("勉強: missing zh", found)
        self.assertIn("missing lemma", found)
        self.assertIn("湯: missing note", found)


class WordQuestionTests(unittest.TestCase):
    def test_shape_prompt_and_single_correct_answer(self):
        q = buildWordChoices("Japanese", "覚悟", "かくご", ["readiness", "(mental) preparedness"], rng=_rng())
        self.assertIsNotNone(q)
        self.assertEqual(q["type"], "word")
        self.assertIn("かくご", q["prompt"])
        self.assertIn("readiness", q["prompt"])
        self.assertNotIn("覚悟", q["prompt"])                  # the answer must not be in the question
        self.assertEqual(sum(c["correct"] for c in q["choices"]), 1)
        self.assertEqual(q["choices"][q["answerIndex"]]["text"], "覚悟")
        self.assertEqual(len({c["text"] for c in q["choices"]}), len(q["choices"]))

    def test_homophones_are_offered_because_the_meaning_is_shown(self):
        seen = set()
        for seed in range(20):
            q = buildWordChoices("Japanese", "橋", "はし", ["bridge"], rng=_rng(seed))
            seen.update(c["text"] for c in q["choices"])
        self.assertTrue(seen & {"箸", "端"})

    def test_a_homophone_that_shares_the_meaning_is_never_offered(self):
        for seed in range(20):
            q = buildWordChoices("Japanese", "橋", "はし", ["bridge"], rng=_rng(seed))
            for c in q["choices"]:
                if not c["correct"]:
                    self.assertNotIn("bridge", c["gloss"].lower())

    def test_none_when_there_is_nothing_to_ask(self):
        self.assertIsNone(buildWordChoices("Japanese", "ふわふわ", "ふわふわ", ["fluffy"]))   # no kanji
        self.assertIsNone(buildWordChoices("Japanese", "覚悟", "かくご", []))                  # no meaning to show
        self.assertIsNone(buildWordChoices("Japanese", "覚悟", "", ["readiness"]))             # no reading
        self.assertIsNone(buildWordChoices("Korean", "사랑", "사랑", ["love"]))


class FalseFriendQuestionTests(unittest.TestCase):
    def test_mandarin_sense_is_the_tempting_wrong_answer(self):
        q = buildFalseFriendChoices("Japanese", "手紙", ["letter", "note"], rng=_rng())
        self.assertIsNotNone(q)
        self.assertEqual(q["type"], "falseFriend")
        self.assertIsNone(q["prompt"])                          # the word itself stays on screen
        texts = [c["text"] for c in q["choices"]]
        self.assertIn("toilet paper", texts)
        self.assertEqual(q["choices"][q["answerIndex"]]["text"], "letter; note")
        trap = next(c for c in q["choices"] if c["text"] == "toilet paper")
        self.assertFalse(trap["correct"])
        self.assertIn("Mandarin", trap["why"])

    def test_options_are_distinct_and_never_repeat_the_answer(self):
        for seed in range(15):
            q = buildFalseFriendChoices("Japanese", "約束", ["promise", "agreement"], rng=_rng(seed))
            texts = [c["text"].lower() for c in q["choices"]]
            self.assertEqual(len(texts), len(set(texts)))
            self.assertGreaterEqual(len(texts), 3)

    def test_only_words_on_the_list_get_one(self):
        self.assertIsNone(buildFalseFriendChoices("Japanese", "覚醒", ["awakening"]))
        self.assertIsNone(buildFalseFriendChoices("Japanese", "手紙", []))
        self.assertIsNone(buildFalseFriendChoices("Korean", "手紙", ["letter"]))


class BuildQuestionTests(unittest.TestCase):
    def test_a_normal_word_only_gets_reading_or_word_questions(self):
        types = set()
        for seed in range(40):
            q = buildQuestion("Japanese", "覚醒", "かくせい", ["awakening"], rng=_rng(seed))
            if q:
                types.add(q["type"])
        self.assertTrue(types <= {"reading", "word"})
        self.assertEqual(types, {"reading", "word"})            # and both do come up

    def test_a_false_friend_word_gets_all_three_over_time(self):
        types = {buildQuestion("Japanese", "手紙", "てがみ", ["letter"], rng=_rng(s))["type"] for s in range(60)}
        self.assertEqual(types, {"reading", "word", "falseFriend"})

    def test_reading_questions_keep_the_word_on_screen(self):
        for seed in range(30):
            q = buildQuestion("Japanese", "生活", "せいかつ", ["life"], rng=_rng(seed))
            if q["type"] == "reading":
                self.assertIsNone(q["prompt"])
                self.assertTrue(q["label"])
                return
        self.fail("no reading question came up")

    def test_falls_back_to_none_when_no_type_can_be_built(self):
        self.assertIsNone(buildQuestion("Japanese", "ふわふわ", "ふわふわ", ["fluffy"], rng=_rng()))
        self.assertIsNone(buildQuestion("Korean", "사랑", "사랑", ["love"], rng=_rng()))


if __name__ == "__main__":
    unittest.main()
