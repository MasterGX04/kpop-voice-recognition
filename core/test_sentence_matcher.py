"""
Tests for core/sentence_bank.py and core/sentence_matcher.py (need data/sentences/tatoeba.json - build it with data/sentences/build.py).
Tempdir-based like core.test_level_loader, so the real DB is never touched. Run with:
    python -m unittest core.test_sentence_matcher -v
"""

import os
import shutil
import tempfile
import unittest

from core import level_loader, sentence_bank, sentence_matcher, vocab_store_ja
from core.vocab_db import getConnection


class BankTests(unittest.TestCase):
    def test_picks_easy_distinct_sentences_containing_the_word(self):
        rows = sentence_bank.candidatesFor("学校", limit=3)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertIn("学校", row["ja"])
            self.assertLessEqual(row["lv"], 1)
            self.assertLessEqual(row["unk"], 1)
        self.assertEqual(len({r["ja"][:6] for r in rows}), 3)

    def test_kana_card_matches_its_kanji_spelling_only_when_meanings_agree(self):
        gloss = level_loader.resolveEntry("嬉しい")["japaneseMeaning"]["gloss"][0]
        rows = sentence_bank.candidatesFor("うれしい", "うれしい", gloss, limit=2)
        self.assertTrue(rows and all("嬉" in r["ja"] or "うれし" in r["ja"] for r in rows))
        self.assertEqual(sentence_bank.candidatesFor("うれしい", "うれしい", "a made-up meaning", limit=2), [])

    def test_homophone_with_another_meaning_is_not_matched(self):
        # はし (chopsticks) must not collect sentences about 橋 (bridge)
        rows = sentence_bank.candidatesFor("はし", "はし", "chopsticks", limit=3)
        self.assertFalse([r for r in rows if "橋" in r["ja"]])


class _TempDbCase(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)

    def _occurrences(self, lemma):
        conn = getConnection()
        try:
            return conn.execute(
                """SELECT o.group_name, o.song_title, o.lyric_line, o.lyric_id FROM vocab_occurrence_ja o
                   JOIN vocab_ja v ON v.id = o.vocab_ja_id WHERE v.lemma = ?""", (lemma,)).fetchall()
        finally:
            conn.close()


class TatoebaTests(_TempDbCase):
    def test_preview_writes_nothing_and_apply_attaches_with_translation(self):
        vocab_store_ja.upsertVocab(level_loader.resolveEntry("学校"))
        preview = sentence_matcher.attachTatoeba(apply=False)
        self.assertEqual((preview["matched"], preview["sentences"]), (1, 3))
        self.assertEqual(self._occurrences("学校"), [])
        sentence_matcher.attachTatoeba(apply=True)
        occs = self._occurrences("学校")
        self.assertEqual(len(occs), 3)
        self.assertEqual({o[:2] for o in occs}, {("Sentences", "Tatoeba")})
        self.assertTrue(sentence_matcher.getTranslation(occs[0][3]))
        self.assertEqual(vocab_store_ja.getOccurrences(1)[0]["translation"], sentence_matcher.getTranslation(occs[0][3]))

    def test_rerun_never_duplicates_and_cards_with_sentences_are_left_alone(self):
        vocab_store_ja.upsertVocab(level_loader.resolveEntry("学校"))
        sentence_matcher.attachTatoeba(apply=True)
        again = sentence_matcher.attachTatoeba(apply=True)
        self.assertEqual(again["cards"], 0)
        self.assertEqual(len(self._occurrences("学校")), 3)


class OwnSentenceTests(_TempDbCase):
    def test_own_sentence_attaches_to_every_card_it_contains_even_with_existing_sentences(self):
        for word in ("学校", "先生"):
            vocab_store_ja.upsertVocab(level_loader.resolveEntry(word))
        sentence_matcher.attachTatoeba(apply=True)
        r = sentence_matcher.attachOwn(apply=True, sentences=[("先生は学校にいます。", "The teacher is at school."), ("全然関係ない文章", None)])
        self.assertEqual(r["attached"], 2)
        self.assertEqual(r["unmatched"], ["全然関係ない文章"])
        for word in ("学校", "先生"):
            mine = [o for o in self._occurrences(word) if o[1] == "My sentences"]
            self.assertEqual(len(mine), 1)
            self.assertEqual(sentence_matcher.getTranslation(mine[0][3]), "The teacher is at school.")

    def test_own_file_parsing_skips_comments_and_reads_english_after_a_tab(self):
        path = os.path.join(self._tmpDir, "own.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# note\n\n学校に行く。\tI go to school.\n先生です。\n")
        self.assertEqual(sentence_matcher.readOwnSentences(path), [("学校に行く。", "I go to school."), ("先生です。", None)])


class KanjiRankTests(unittest.TestCase):
    def test_kanji_sentence_beats_hiragana_heavy_one(self):
        from core import sentence_bank
        heavy = {"unk": 0, "lv": 1, "ja": "あかちゃんはみんなかわいいわ。"}
        kanji = {"unk": 0, "lv": 1, "ja": "赤ちゃんは大丈夫？"}
        self.assertLess(sentence_bank.rankOf(kanji, "赤ちゃん"), sentence_bank.rankOf(heavy, "赤ちゃん"))

    def test_sentence_showing_the_words_kanji_beats_one_spelling_it_in_kana(self):
        from core import sentence_bank
        kana = {"unk": 0, "lv": 1, "ja": "彼はひどくやせた。"}
        kanji = {"unk": 0, "lv": 1, "ja": "病気で痩せたよ。"}
        self.assertLess(sentence_bank.rankOf(kanji, "痩せる"), sentence_bank.rankOf(kana, "痩せる"))


if __name__ == "__main__":
    unittest.main()

