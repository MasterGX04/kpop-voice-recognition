import random
import re
import unittest

from core import connect_quiz as C

# Simplified-only characters that must never appear in this module's Chinese (the learner reads Traditional).
_SIMPLIFIED = "还说这个没对为么时吗经开关后见语读应处边认让话"


class PickTests(unittest.TestCase):
    def test_every_item_has_exactly_one_correct_option_among_four_distinct_connectors(self):
        for item in C.PICK_ITEMS:
            q = C.buildPickQuestion(random.Random(1), item)
            self.assertEqual(len(q["choices"]), 4, item["a"])
            self.assertEqual(sum(o["correct"] for o in q["choices"]), 1, item["a"])
            self.assertEqual(len({o["text"] for o in q["choices"]}), 4, item["a"])
            self.assertTrue(q["choices"][q["answerIndex"]]["correct"])
            self.assertIn("___", q["english"])

    def test_no_item_offers_two_near_synonyms(self):
        for item in C.PICK_ITEMS:
            ids = {item["answer"], *item["wrong"]}
            self.assertFalse({"soshite", "sorekara"} <= ids, item["a"])
            self.assertFalse({"demo", "shikashi"} <= ids, item["a"])
            self.assertFalse({"soretomo", "mataha"} <= ids, item["a"])

    def test_the_connector_is_never_already_written_into_the_sentences(self):
        for item in C.PICK_ITEMS:
            for cid in [item["answer"], *item["wrong"]]:
                self.assertNotIn(C.CONNECTORS[cid][0], item["a"] + item["b"], (item["a"], cid))

    def test_chinese_is_traditional(self):
        text = "".join(c[2] + c[3] for c in C.CONNECTORS.values()) + "".join(i["note"] for i in C.JOIN_ITEMS)
        self.assertEqual([ch for ch in text if ch in _SIMPLIFIED], [])


class JoinTests(unittest.TestCase):
    def test_every_accepted_sentence_grades_as_correct(self):
        for item in C.JOIN_ITEMS:
            for accepted in item["accepted"]:
                self.assertTrue(C.isCorrect(item["accepted"], accepted), accepted)

    def test_kana_spelling_and_punctuation_do_not_matter(self):
        accepted = ["朝ごはんを食べて学校に行く"]
        self.assertTrue(C.isCorrect(accepted, "朝ごはんを食べて、学校に行く。"))
        self.assertTrue(C.isCorrect(accepted, "あさごはんをたべてがっこうにいく"))

    def test_a_wrong_connector_or_a_wrong_conjugation_is_wrong(self):
        self.assertFalse(C.isCorrect(["疲れたから早く寝る"], "疲れるから早く寝る"))
        self.assertFalse(C.isCorrect(["疲れたから早く寝る"], "疲れたので早く寝る"))
        self.assertFalse(C.isCorrect(["駅に着いたら電話する"], "駅に着くたら電話する"))
        self.assertFalse(C.isCorrect(["りんごとみかん"], ""))

    def test_buildQuestion_modes(self):
        rng = random.Random(0)
        self.assertEqual(C.buildQuestion("pick", rng)["type"], "pick")
        self.assertEqual(C.buildQuestion("join", rng)["type"], "join")
        self.assertEqual({C.buildQuestion("mix", random.Random(s))["type"] for s in range(20)}, {"pick", "join"})


if __name__ == "__main__":
    unittest.main()
