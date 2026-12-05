import unittest

from core import grammar_grade, grammar_quiz


class ColloquialNegativeTests(unittest.TestCase):
    def score(self, lemma, ops, terminal, typed):
        target, pool = grammar_quiz._chainFor(lemma, ops, terminal)
        return grammar_grade.grade(typed, target, pool)["score"]

    def test_na_adjective_negative_polite_accepts_nai_desu(self):
        self.assertEqual(self.score("孤独", ("negative",), "desu", "孤独じゃないです"), 100)
        self.assertEqual(self.score("孤独", ("negative",), "desu", "孤独ではないです"), 100)
        self.assertEqual(self.score("孤独", ("negative",), "deshita", "孤独じゃなかったです"), 100)

    def test_verb_polite_negative_accepts_plain_negative_plus_desu(self):
        self.assertEqual(self.score("行く", ("polite",), "masen", "行かないです"), 100)
        self.assertEqual(self.score("食べる", ("polite",), "masendeshita", "食べなかったです"), 100)


class NaMeaningTests(unittest.TestCase):
    def test_meaning_shows_that_the_copula_is_negated(self):
        self.assertEqual(grammar_quiz.naMeaning("solitude; loneliness", ("negative",), "desu"),
                         "it is not “solitude” (polite)")
        self.assertEqual(grammar_quiz.naMeaning("quiet", (), "past"), "it was “quiet”")

    def test_no_gloss_or_template_gives_none(self):
        self.assertIsNone(grammar_quiz.naMeaning("", (), "dict"))
        self.assertIsNone(grammar_quiz.naMeaning("quiet", ("negative",), "attributive"))


if __name__ == "__main__":
    unittest.main()
