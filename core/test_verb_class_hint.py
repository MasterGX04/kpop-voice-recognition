import unittest

from core import grammar_quiz


class VerbClassHintTests(unittest.TestCase):
    def hint(self, lemma):
        found = grammar_quiz.classifyLemma(lemma)
        return grammar_quiz.verbClassHint(*found)["label"]

    def test_ichidan(self):
        for lemma in ("食べる", "見る", "起きる"):
            self.assertTrue(self.hint(lemma).startswith("Ichidan"), lemma)

    def test_look_alikes_are_godan(self):
        for lemma in ("帰る", "切る", "入る", "知る", "走る"):
            self.assertIn("look-alike", self.hint(lemma), lemma)

    def test_plain_godan_and_irregular(self):
        self.assertEqual(self.hint("作る"), "Godan (る)")
        self.assertEqual(self.hint("飲む"), "Godan (む)")
        self.assertIn("行く", self.hint("行く"))
        self.assertEqual(self.hint("する"), "Irregular (する)")
        self.assertEqual(self.hint("来る"), "Irregular (来る)")

    def test_adjectives_have_no_hint(self):
        self.assertIsNone(grammar_quiz.verbClassHint("高い", ("adj-i",)))


if __name__ == "__main__":
    unittest.main()
