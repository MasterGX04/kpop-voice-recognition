"""Tests for core/romaji.py. Run with: python -m unittest core.test_romaji"""

import unittest

from core.romaji import romajiToHiragana, toHiraganaQuery


class RomajiTests(unittest.TestCase):
    def test_names_from_the_manga_examples(self):
        for romaji, kana in [("sana", "さな"), ("mina", "みな"), ("myoui", "みょうい"), ("kazuha", "かずは"),
                             ("takamaki an", "たかまき あん"), ("amamiya ren", "あまみや れん"), ("rei", "れい"),
                             ("minatozaki", "みなとざき"), ("akechi goro", "あけち ごろ"), ("kitagawa yusuke", "きたがわ ゆすけ")]:
            self.assertEqual(romajiToHiragana(romaji), kana, romaji)

    def test_hepburn_and_kunrei_spellings(self):
        self.assertEqual(romajiToHiragana("shi chi tsu fu ji"), "し ち つ ふ じ")
        self.assertEqual(romajiToHiragana("si ti tu hu zi"), "し ち つ ふ じ")
        self.assertEqual(romajiToHiragana("sha shu sho cha jo ryo"), "しゃ しゅ しょ ちゃ じょ りょ")

    def test_n(self):
        self.assertEqual(romajiToHiragana("shinnosuke"), "しんのすけ")
        self.assertEqual(romajiToHiragana("shin'ichi"), "しんいち")
        self.assertEqual(romajiToHiragana("kenta"), "けんた")
        self.assertEqual(romajiToHiragana("ken"), "けん")
        self.assertEqual(romajiToHiragana("konnichiwa"), "こんにちわ")
        self.assertEqual(romajiToHiragana("kannna"), "かんな")
        self.assertEqual(romajiToHiragana("ann"), "あん")

    def test_doubled_consonant_is_a_small_tsu(self):
        self.assertEqual(romajiToHiragana("kitte"), "きって")
        self.assertEqual(romajiToHiragana("matcha"), "まっちゃ")
        self.assertEqual(romajiToHiragana("zappa"), "ざっぱ")
        self.assertEqual(romajiToHiragana("ltu"), "っ")

    def test_long_vowels_and_separators(self):
        self.assertEqual(romajiToHiragana("yuuki"), "ゆうき")
        self.assertEqual(romajiToHiragana("Ōno"), "おうの")
        self.assertEqual(romajiToHiragana("myou-i"), "みょうい")

    def test_case_and_passthrough(self):
        self.assertEqual(romajiToHiragana("SANA"), "さな")
        self.assertEqual(romajiToHiragana("さな sana 湊"), "さな さな 湊")
        self.assertEqual(romajiToHiragana(""), "")

    def test_query_normalisation(self):
        self.assertEqual(toHiraganaQuery("Myoui"), "みょうい")
        self.assertEqual(toHiraganaQuery("みょうい"), "みょうい")
        self.assertEqual(toHiraganaQuery("ミョウイ"), "みょうい")
        self.assertEqual(toHiraganaQuery(" takamaki  an "), "たかまきあん")
        self.assertEqual(toHiraganaQuery("たかまき あん"), "たかまきあん")


if __name__ == "__main__":
    unittest.main()
