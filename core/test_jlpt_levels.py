"""
Tests for core/jlpt_levels.py (.claude/JLPT_LEVEL_STRIP_PLAN.md, M1), run against the real compact
data/jlpt/levels.json. Run with:
    python -m unittest core.test_jlpt_levels -v
"""

import unittest

from core import jlpt_levels


class JlptLevelTests(unittest.TestCase):
    def test_kanji_levels(self):
        self.assertEqual(jlpt_levels.getKanjiLevel("強"), "N4")
        self.assertEqual(jlpt_levels.getKanjiLevel("脳"), "N2")
        self.assertEqual(jlpt_levels.getKanjiLevel("隠"), "N1")

    def test_kanji_not_on_a_list(self):
        self.assertIsNone(jlpt_levels.getKanjiLevel("あ"))
        self.assertIsNone(jlpt_levels.getKanjiLevel(""))

    def test_vocab_by_lemma(self):
        self.assertEqual(jlpt_levels.getVocabLevel("電話"), "N5")

    def test_vocab_falls_back_to_reading_for_kana_words(self):
        # 何時 is stored in the lyric DB with the kanji lemma; the list has the kana word.
        self.assertIsNone(jlpt_levels.getVocabLevel("zzz-not-a-word"))
        self.assertEqual(jlpt_levels.getVocabLevel("zzz-not-a-word", "もう"),
                         jlpt_levels.getVocabLevel("もう"))
        self.assertIsNotNone(jlpt_levels.getVocabLevel("zzz-not-a-word", "もう"))

    def test_word_normally_written_in_kana_gets_the_kana_words_easier_level(self):
        # 何処 is listed as N1 but どこ is N5; the lyric shows どこ, so N5 is the useful answer.
        self.assertEqual(jlpt_levels.getVocabLevel("何処"), "N1")
        self.assertEqual(jlpt_levels.getVocabLevel("何処", "どこ"), "N5")

    def test_old_form_characters_use_the_modern_forms_level(self):
        self.assertEqual(jlpt_levels.getVocabLevel("殘る", "のこる"), "N4")     # 残る
        self.assertEqual(jlpt_levels.getVocabLevel("隨分"), "N3")                # 随分
        self.assertEqual(jlpt_levels.getVocabLevel("樣"), "N3")                  # 様
        self.assertEqual(jlpt_levels.getKanjiLevel("遲"), "N3")                  # 遅
        self.assertEqual(jlpt_levels.getKanjiLevel("觸"), "N2")                  # 触

    def test_explicit_word_variants(self):
        self.assertEqual(jlpt_levels.getVocabLevel("想う", "おもう"), "N4")      # 思う
        self.assertEqual(jlpt_levels.getVocabLevel("出逢う", "であう"), "N3")    # 出会う
        self.assertEqual(jlpt_levels.getVocabLevel("失くす", "なくす"), "N5")    # 無くす
        self.assertEqual(jlpt_levels.getVocabLevel("隣り", "となり"), "N5")      # 隣
        self.assertEqual(jlpt_levels.getVocabLevel("計れる", "はかる"), "N3")    # 計る
        self.assertEqual(jlpt_levels.getVocabLevel("町角", "まちかど"), "N2")    # 街角

    def test_variants_do_not_invent_levels_for_unmapped_words(self):
        # 想い (noun) is deliberately NOT mapped to 思い: 思い is itself not in the list.
        self.assertIsNone(jlpt_levels.getVocabLevel("想い", "おもい"))

    def test_every_variant_target_is_really_on_a_list(self):
        for src, dst in jlpt_levels._VARIANT_WORDS.items():
            self.assertIsNotNone(jlpt_levels.getVocabLevel(dst), f"{src} -> {dst} has no level")
        vocab = jlpt_levels._loadLevels()["vocab"]
        for src, dst in jlpt_levels._VARIANT_CHARS.items():
            # 繋 has no kanji level of its own but is in the listed word 繋げる, so accept either.
            self.assertTrue(jlpt_levels.getKanjiLevel(dst) or any(dst in w for w in vocab),
                            f"{src} -> {dst} is on no list")

    def test_vocab_not_on_a_list(self):
        self.assertIsNone(jlpt_levels.getVocabLevel("紛らわす"))

    def test_describe_word_pairs_kun_and_on_per_kanji(self):
        info = jlpt_levels.describeWord("強い", "つよい")
        self.assertEqual([r["char"] for r in info["kanji"]], ["強"])
        row = info["kanji"][0]
        self.assertEqual(row["level"], "N4")
        self.assertEqual(row["on"], ["キョウ", "ゴウ"])
        self.assertIn("つよ.い", row["kun"])

    def test_describe_word_lists_each_distinct_kanji_in_order(self):
        rows = jlpt_levels.describeWord("脳裏")["kanji"]
        self.assertEqual([r["char"] for r in rows], ["脳", "裏"])
        self.assertEqual(rows[0]["on"], ["ノウ", "ドウ"])
        self.assertEqual([r["char"] for r in jlpt_levels.describeWord("日々")["kanji"]], ["日"])

    def test_describe_word_with_no_kanji_or_no_level(self):
        info = jlpt_levels.describeWord("もう", "もう")
        self.assertEqual(info["kanji"], [])
        self.assertIsNotNone(info["jlptLevel"])
        self.assertIsNone(jlpt_levels.describeWord("紛らわす")["jlptLevel"])


if __name__ == "__main__":
    unittest.main()
