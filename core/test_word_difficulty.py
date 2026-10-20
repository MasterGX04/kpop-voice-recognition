"""
Tests for core/word_difficulty.py, against the real data/jlpt/levels.json and data/jmdict/priority.json. Run with:
    python -m unittest core.test_word_difficulty -v
"""

import unittest

from core import word_difficulty as wd


class WordDifficultyTests(unittest.TestCase):
    def bucket(self, lemma, reading=None, cognate=False):
        return wd.classify(lemma, reading, cognate)["bucket"]

    def test_a_basic_word_missing_from_the_jlpt_list_is_easy(self):
        self.assertIsNone(wd.classify("顔", "かお")["level"])                    # the premise: the list lacks it
        self.assertEqual(self.bucket("顔", "かお"), "easy")                       # common + only N5-N3 kanji

    def test_a_listed_but_mis_levelled_basic_word_is_rescued(self):
        # The list tags these N1 although they are everyday words; the easier of list and form wins.
        for lemma, reading in [("決まる", "きまる"), ("明るい", "あかるい"), ("答え", "こたえ"), ("曲", "きょく")]:
            self.assertEqual(wd.classify(lemma, reading)["level"], "N1", lemma)
            self.assertEqual(self.bucket(lemma, reading), "easy", lemma)

    def test_a_listed_easy_word_stays_easy(self):
        self.assertEqual(self.bucket("見る", "みる"), "easy")
        self.assertEqual(self.bucket("もう", "もう"), "easy")

    def test_words_in_no_priority_list_are_rare(self):
        for lemma, reading in [("拠り所", "よりどころ"), ("振り解く", "ふりほどく"), ("毒林檎", "どくりんご")]:
            self.assertEqual(self.bucket(lemma, reading), "rare", lemma)

    def test_common_words_with_a_harder_kanji_are_mid_not_easy(self):
        # 圧力 / 官僚 are frequent in newspapers but are not basic, and 圧 / 僚 are not N5-N3 kanji.
        self.assertEqual(self.bucket("圧力", "あつりょく"), "mid")
        self.assertEqual(self.bucket("官僚", "かんりょう"), "mid")

    def test_tagged_but_uncommon_words_are_hard(self):
        self.assertEqual(self.bucket("紡ぐ", "つむぐ"), "hard")

    def test_a_confirmed_cognate_outranks_everything(self):
        self.assertEqual(self.bucket("拠り所", "よりどころ", cognate=True), "cognate")
        self.assertEqual(self.bucket("圧力", "あつりょく", cognate=True), "cognate")

    def test_a_kanji_words_reading_is_not_used_to_find_a_homophone(self):
        # The reading もう is a common word, but 欝欝欝 is not; looking up the reading would wrongly call it easy.
        self.assertEqual(wd.formBucket("欝欝欝", "もう"), "rare")

    def test_a_kana_word_is_looked_up_by_its_kana(self):
        self.assertEqual(wd.formBucket("ほら", "ほら"), "easy")

    def test_variant_spellings_are_checked_too(self):
        # 想う is the poetic spelling; the explicit variant table points it at 思う.
        self.assertEqual(self.bucket("想う", "おもう"), "easy")

    def test_the_easier_source_wins_when_they_disagree(self):
        self.assertLessEqual(wd.BUCKET_RANK[wd.classify("決まる", "きまる")["bucket"]],
                             wd.BUCKET_RANK[wd.classify("決まる", "きまる")["formBucket"]])


if __name__ == "__main__":
    unittest.main()
