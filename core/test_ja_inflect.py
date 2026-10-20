"""Tests for core/ja_inflect.py. Run with: python -m unittest core.test_ja_inflect -v"""

import unittest

from core import ja_inflect as J

GODAN_MU = ["Godan verb with 'mu' ending", "transitive verb"]


class ConvTypeTests(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(J.convType(GODAN_MU, "挑む"), ("v5", "む"))
        self.assertEqual(J.convType(["Ichidan verb", "transitive verb"], "食べる"), ("v1",))
        self.assertEqual(J.convType(["Godan verb - Iku/Yuku special class"], "行く"), ("v5-iku",))
        self.assertEqual(J.convType(["adjective (keiyoushi)"], "美しい"), ("adj-i",))
        self.assertEqual(J.convType(["suru verb - special class"], "愛する"), ("vs",))

    def test_unsupported_classes_are_none(self):
        self.assertIsNone(J.convType(["Kuru verb - special class"], "来る"))
        self.assertIsNone(J.convType(["Godan verb with 'ru' ending (irregular verb)"], "有る"))
        self.assertIsNone(J.convType(["adjective (keiyoushi) - yoi/ii class"], "良い"))
        self.assertIsNone(J.convType(["noun (common) (futsuumeishi)"], "手紙"))
        # a suru-noun is a noun, even though JMdict also tags it "suru verb - included"
        self.assertIsNone(J.convType(["noun or participle which takes the aux. verb suru", "suru verb - included"],
                                     "勉強する"))


class InflectTests(unittest.TestCase):
    def test_godan_forms(self):
        mu, ku, gu, u, iku = ("v5", "む"), ("v5", "く"), ("v5", "ぐ"), ("v5", "う"), ("v5-iku",)
        cases = [
            ("挑む", mu, "連用形-撥音便", "挑ん"), ("挑む", mu, "連用形-一般", "挑み"), ("挑む", mu, "未然形-一般", "挑ま"),
            ("聞く", ku, "連用形-イ音便", "聞い"), ("泳ぐ", gu, "連用形-イ音便", "泳い"),
            ("買う", u, "連用形-促音便", "買っ"), ("買う", u, "未然形-一般", "買わ"), ("会う", u, "意志推量形", "会おう"),
            ("行く", iku, "連用形-促音便", "行っ"), ("行く", iku, "意志推量形", "行こう"),
            ("書く", ku, "仮定形-一般", "書け"), ("書く", ku, "終止形-一般", "書く"),
        ]
        for lemma, conj, form, want in cases:
            self.assertEqual(J.inflect(lemma, conj, form), want, (lemma, form))

    def test_forms_a_class_cannot_take_are_none(self):
        self.assertIsNone(J.inflect("挑む", ("v5", "む"), "連用形-促音便"))   # む verbs sound-change to ん
        self.assertIsNone(J.inflect("聞く", ("v5", "く"), "連用形-撥音便"))
        self.assertIsNone(J.inflect("食べる", ("v1",), "連用形-撥音便"))
        self.assertIsNone(J.inflect("美しい", ("adj-i",), "連用形-イ音便"))
        self.assertIsNone(J.inflect("手紙", None, "連用形-一般"))

    def test_ichidan_suru_and_adjective(self):
        self.assertEqual(J.inflect("食べる", ("v1",), "連用形-一般"), "食べ")
        self.assertEqual(J.inflect("食べる", ("v1",), "意志推量形"), "食べよう")
        self.assertEqual(J.inflect("愛する", ("vs",), "連用形-一般"), "愛し")
        self.assertEqual(J.inflect("愛する", ("vs",), "未然形-セ"), "愛せ")
        self.assertEqual(J.inflect("美しい", ("adj-i",), "連用形-一般"), "美しく")
        self.assertEqual(J.inflect("美しい", ("adj-i",), "語幹-一般"), "美し")
        self.assertEqual(J.inflect("欲しい", ("adj-i",), "連用形-促音便"), "欲しかっ")

    def test_voiced_te_class(self):
        for ending, want in (("ぐ", True), ("ぬ", True), ("ぶ", True), ("む", True), ("く", False), ("う", False)):
            self.assertEqual(J.voicedTe(("v5", ending)), want, ending)
        self.assertFalse(J.voicedTe(("v1",)))
        self.assertFalse(J.voicedTe(None))


if __name__ == "__main__":
    unittest.main()
