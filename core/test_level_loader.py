"""
Tests for core/level_loader.py. Tempdir-based like core.test_text_store, so the real DB is never touched. Run with:
    python -m unittest core.test_level_loader -v
"""

import os
import shutil
import tempfile
import unittest

from core import level_loader, vocab_store_ja
from core.vocab_db import getConnection


class ListTests(unittest.TestCase):
    def test_alternatives_are_split_and_unique(self):
        words = level_loader.listLevelWords("N5")
        self.assertIn("いい", words)
        self.assertIn("よい", words)
        self.assertNotIn("いい/よい", words)
        self.assertEqual(len(words), len(set(words)))

    def test_space_and_comma_separated_entries_are_split(self):
        words = level_loader.listLevelWords("N5")
        self.assertIn("観る", words)
        self.assertNotIn("見る 観る", words)
        self.assertFalse([w for w in words if " " in w or "、" in w])

    def test_bad_level_is_rejected(self):
        with self.assertRaises(ValueError):
            level_loader.listLevelWords("N9")


class ResolveTests(unittest.TestCase):
    def test_kanji_word_matches_tagger_lemma(self):
        self.assertEqual(level_loader.resolveEntry("学校")["lemma"], "学校")

    def test_book_kana_kept_when_tagger_picks_rare_kanji(self):
        entry = level_loader.resolveEntry("いじめる")
        self.assertEqual(entry["lemma"], "いじめる")
        self.assertEqual(entry["lemmaReading"], "いじめる")

    def test_existing_kanji_card_wins_over_kana_spelling(self):
        self.assertEqual(level_loader.resolveEntry("いじめる", have={"苛める"})["lemma"], "苛める")

    def test_kana_spelled_in_book_displays_as_kanji_lemma(self):
        entry = level_loader.resolveEntry("あかちゃん")
        self.assertEqual(entry["lemma"], "赤ちゃん")
        self.assertEqual(entry["surface"], "赤ちゃん")

    def test_katakana_word_gets_a_card_entry(self):
        entry = level_loader.resolveEntry("ケーキ")
        self.assertEqual(entry["lemma"], "ケーキ")
        self.assertEqual(entry["lemmaReading"], "けーき")
        self.assertEqual(entry["japaneseMeaning"]["status"], "found")

    def test_split_by_tagger_is_built_from_the_listed_spelling(self):
        entry = level_loader.resolveEntry("お土産")
        self.assertEqual(entry["lemma"], "お土産")
        self.assertEqual(entry["lemmaReading"], "おみやげ")


class LoadTests(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)

    def _count(self):
        conn = getConnection()
        try:
            return conn.execute("SELECT COUNT(*) FROM vocab_ja").fetchone()[0]
        finally:
            conn.close()

    def test_preview_writes_nothing(self):
        result = level_loader.loadLevel("N4", apply=False, limit=5)
        self.assertEqual(len(result["added"]), 5)
        self.assertEqual(self._count(), 0)

    def test_apply_creates_new_cards_without_occurrences_and_is_rerunnable(self):
        first = level_loader.loadLevel("N4", apply=True, limit=8)
        self.assertEqual(self._count(), len(first["added"]))
        conn = getConnection()
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM vocab_occurrence_ja").fetchone()[0], 0)
            states = {r[0] for r in conn.execute("SELECT reading_state FROM srs_card_ja")}
        finally:
            conn.close()
        self.assertEqual(states, {0})   # all New
        second = level_loader.loadLevel("N4", apply=True, limit=8)
        self.assertTrue(set(first["added"]).isdisjoint(second["added"]))
        self.assertEqual(set(first["added"]), set(second["existing"]))

    def test_existing_card_is_not_touched(self):
        vocab_store_ja.upsertVocab(level_loader.resolveEntry("学校"))
        conn = getConnection()
        conn.execute("UPDATE vocab_ja SET meaning_json = '{\"status\": \"found\", \"gloss\": [\"MINE\"]}', meaning_locked = 1")
        conn.commit()
        conn.close()
        level_loader.loadLevel("N5", apply=True, limit=30)
        conn = getConnection()
        try:
            meaning = conn.execute("SELECT meaning_json FROM vocab_ja WHERE lemma = '学校'").fetchone()[0]
        finally:
            conn.close()
        self.assertIn("MINE", meaning)


if __name__ == "__main__":
    unittest.main()
