"""'Use kana' rules (core/lemma_overrides.py + the hook in text_intake.parseSentence). Scenario: Add text turned とうとう into 蕩々
("vast; calm") and しかる into 然り ("yes"); the learner forces those lemmas to kana. Tempdir DB like core.test_names."""

import os
import shutil
import tempfile
import unittest

from core import expressions, lemma_overrides, text_intake

_NONE_KNOWN = {"status": {}}


def _words(text, overrides):
    parsed = text_intake.parseSentence(text, known=_NONE_KNOWN, names={}, overrides=overrides)
    return {w["lemma"]: w for w in parsed["words"] if w["kind"] == "word"}


class StoreTests(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)

    def test_save_load_delete(self):
        self.assertTrue(lemma_overrides.saveOverride("蕩々", "とうとう"))
        self.assertFalse(lemma_overrides.saveOverride("蕩々", "とうとう"))
        self.assertEqual(lemma_overrides.loadOverrides(), {"蕩々": "とうとう"})
        self.assertEqual(lemma_overrides.listOverrides(), [{"lemma": "蕩々", "kana": "とうとう"}])
        self.assertTrue(lemma_overrides.deleteOverride("蕩々"))
        self.assertEqual(lemma_overrides.loadOverrides(), {})

    def test_save_stores_the_chosen_spelling(self):
        """The rule reaches the database: saving 'つき' with a 突き -> 月 rule makes a 月 card (reading つき), never a 突き card."""
        from core import text_store, vocab_db
        lemma_overrides.saveOverride("突き", "月")
        result = text_store.addSentence("つき", "test source")
        self.assertEqual(result["added"], ["月"])
        conn = vocab_db.getConnection()
        try:
            self.assertEqual(conn.execute("SELECT lemma_reading FROM vocab_ja WHERE lemma = '月'").fetchone()[0], "つき")
            self.assertIsNone(conn.execute("SELECT 1 FROM vocab_ja WHERE lemma = '突き'").fetchone())
        finally:
            conn.close()

    def test_the_replacement_must_be_japanese_and_different(self):
        with self.assertRaises(ValueError):
            lemma_overrides.saveOverride("蕩々", "蕩々")
        with self.assertRaises(ValueError):
            lemma_overrides.saveOverride("蕩々", "toutou")

    def test_the_replacement_can_be_another_spelling(self):
        """Step 2: つき -> 突き is replaced by 月, not just by kana."""
        lemma_overrides.saveOverride("突き", "月")
        self.assertEqual(lemma_overrides.loadOverrides(), {"突き": "月"})


class ParserTests(unittest.TestCase):
    def test_without_a_rule_the_tagger_lemma_stands(self):
        self.assertIn("蕩々", _words("とうとう", {}))

    def test_rule_puts_the_kana_word_back(self):
        words = _words("とうとう", {"蕩々": "とうとう"})
        self.assertNotIn("蕩々", words)
        word = words["とうとう"]
        self.assertEqual(word["overriddenFrom"], "蕩々")
        self.assertEqual(word["reading"], "とうとう")
        self.assertNotIn("vast", " ".join(word["meaning"] or []))     # the wrong word's meaning is gone
        self.assertIn("finally", word["meaning"])      # not the homophone 等々 ("et cetera"): JMdict marks 到頭 "usually kana"

    def test_rule_is_keyed_by_the_lemma_not_the_sound(self):
        """A rule on 然り (しかり) must not touch 叱る (also しかる), which is a different lemma."""
        words = _words("先生に叱られた。", {"然り": "しかる"})
        self.assertIn("叱る", words)
        self.assertIsNone(words["叱る"]["overriddenFrom"])

    def test_rule_only_applies_to_kana_text(self):
        """蕩々 typed in kanji is the learner's choice of word; the rule is for the kana the tagger rewrote."""
        words = _words("蕩々", {"蕩々": "とうとう"})
        self.assertIn("蕩々", words)
        self.assertNotIn("とうとう", words)

    def test_rule_can_pick_another_spelling_of_the_sound(self):
        """つき typed in kana: the tagger says 突き ("thrust"); the learner meant 月. The card is 月 with 月's own meaning."""
        self.assertIn("突き", _words("つき", {}))
        words = _words("つき", {"突き": "月"})
        self.assertNotIn("突き", words)
        word = words["月"]
        self.assertEqual(word["overriddenFrom"], "突き")
        self.assertEqual(word["reading"], "つき")
        self.assertIn("Moon", word["meaning"])


class OptionsTests(unittest.TestCase):
    def test_options_list_every_spelling_with_its_own_meaning(self):
        options = {o["lemma"]: o for o in expressions.spellingOptions("つき", current="突き")}
        self.assertTrue(options["つき"]["kana"])
        self.assertIn("Moon", options["月"]["gloss"])
        self.assertIn("thrust", options["突き"]["gloss"])
        self.assertTrue(options["突き"]["current"])
        self.assertEqual(expressions.spellingOptions("つき")[0]["lemma"], "つき")     # kana first

    def test_a_sound_shared_by_several_words_has_no_single_kana_meaning(self):
        """つき is 月 / 付き / 突き ...: showing one meaning for the kana would be a guess."""
        self.assertEqual(expressions.spellingOptions("つき")[0]["gloss"], [])

    def test_the_kana_word_keeps_its_meaning_when_one_word_is_meant(self):
        self.assertIn("finally", expressions.spellingOptions("とうとう")[0]["gloss"])      # 到頭, usually kana; not 等々

    def test_old_second_readings_come_after_the_main_ones(self):
        """机 lists つき as an old second reading; it must not outrank 月 / 突き."""
        order = [o["lemma"] for o in expressions.spellingOptions("つき")]
        self.assertLess(order.index("月"), order.index("机"))


if __name__ == "__main__":
    unittest.main()
