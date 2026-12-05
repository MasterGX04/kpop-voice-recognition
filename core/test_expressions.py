"""Add text expression merge (core/expressions.py): tokens that spell one JMdict word become one card, in kanji when that is the
usual way to write it. Scenarios come from the N4 vocabulary book (初めての日本語能力試験 N4単語1500), typed in kana."""

import unittest

from core import expressions, text_intake

_NONE_KNOWN = {"status": {}}


def _words(text, known=None):
    parsed = text_intake.parseSentence(text, known=known or _NONE_KNOWN, names={})
    return {w["lemma"]: w for w in parsed["words"] if w["kind"] == "word"}


class MergeTests(unittest.TestCase):
    def test_tattaima_is_one_new_word_not_tatta_and_ima(self):
        """たった今 was 唯 (from たった) + 今; the book teaches it as one word meaning "just now"."""
        words = _words("たった今、帰ったところです。", {"status": {"今": "known", "所": "known"}})
        self.assertIn("たった今", words)
        self.assertNotIn("唯", words)
        self.assertNotIn("今", words)
        self.assertEqual(words["たった今"]["status"], "new")        # the parts being known does not make the expression known
        self.assertIn("just now", words["たった今"]["meaning"])

    def test_imanimo(self):
        words = _words("今にも雨が降りそうだ。")
        self.assertIn("今にも", words)
        self.assertNotIn("今", words)
        self.assertIn("on the verge of (doing)", words["今にも"]["meaning"])

    def test_mousugu_typed_in_kana_becomes_kanji_lemma(self):
        words = _words("もうすぐ着きます。")
        self.assertIn("もう直ぐ", words)
        self.assertEqual(words["もう直ぐ"]["reading"], "もうすぐ")
        self.assertIn("soon", words["もう直ぐ"]["meaning"])

    def test_mousugu_typed_in_kanji_is_the_same_card(self):
        self.assertIn("もう直ぐ", _words("もう直ぐ着きます。"))

    def test_kono_goro_follows_the_card_the_learner_already_has(self):
        """UniDic's 此の頃 is a card in the deck; the kana expression must not create a second card as この頃."""
        found = expressions.findExpression("このごろ", "このごろ", {"status": {"此の頃": "known"}})
        self.assertEqual(found["lemma"], "此の頃")
        self.assertEqual(expressions.findExpression("このごろ", "このごろ", _NONE_KNOWN)["lemma"], "この頃")

    def test_kana_stays_kana_when_the_kanji_spelling_is_one_nobody_writes(self):
        """それでは -> 其れでは, これから -> 是から: JMdict has them, but they are not how the words are written."""
        self.assertEqual(expressions.findExpression("それでは", "それでは", _NONE_KNOWN)["lemma"], "それでは")
        self.assertEqual(expressions.findExpression("これから", "これから", _NONE_KNOWN)["lemma"], "これから")

    def test_everyday_kana_words_are_not_forced_into_kanji(self):
        """いつも (何時も), そのまま (其の儘), どこでも (何処でも): the kanji exist in JMdict but the kana is how they are written."""
        for kana in ("いつも", "そのまま", "どこでも", "いつでも"):
            self.assertEqual(expressions.findExpression(kana, kana, _NONE_KNOWN)["lemma"], kana, kana)

    def test_homophones_are_not_guessed(self):
        """どうか is 同化 and 如何か; いつか is 五日 and 何時か - the kana alone cannot say which, so nothing is merged or converted."""
        self.assertIsNone(expressions.findExpression("どうか", "どうか", _NONE_KNOWN))
        self.assertNotIn("同化", _words("読むかどうかわからない。"))
        self.assertNotIn("５日", _words("いつか会いたい。"))

    def test_topic_particle_is_not_swallowed(self):
        """今日は is the greeting こんにちは in JMdict, but 今日は何か... is 今日 + the topic marker は."""
        words = _words("今日は何か食べたい。")
        self.assertIn("今日", words)
        self.assertNotIn("今日は", words)

    def test_inflected_verb_stem_is_not_merged(self):
        """JMdict lists しまった ("oops") and 夢見 (noun) - but in 食べてしまった / 夢見て they are inflections of しまう / 夢見る."""
        self.assertNotIn("しまった", _words("食べてしまった。"))
        self.assertNotIn("夢見", _words("夢見てよう。"))

    def test_noun_plus_particle_is_not_merged(self):
        """上に is a JMdict adverb ("moreover"), but 机の上に本 means "on the desk"."""
        words = _words("机の上に本がある。")
        self.assertIn("上", words)
        self.assertNotIn("上に", words)

    def test_auxiliary_sou_da_is_not_merged(self):
        """そうだ is a JMdict phrase, but in 降りそうだ it is the "looks like" ending."""
        self.assertNotIn("そうだ", _words("雨が降りそうだ。"))

    def test_jlpt_word_ending_in_a_particle_is_merged(self):
        """これから / できるだけ are two tokens ending in a particle but are listed as words."""
        self.assertIn("これから", _words("これから勉強します。"))
        self.assertIn("出来るだけ", _words("できるだけ頑張ります。"))

    def test_conjugated_verb_that_jmdict_lists_as_a_phrase_stays_a_verb(self):
        """来た is a JMdict phrase ("here it comes") - お母さんが来た must still give お母さん and the verb 来る."""
        words = _words("お母さんが来た。")
        self.assertIn("来る", words)
        self.assertNotIn("来た", words)

    def test_kana_only_word_gets_a_meaning(self):
        """もう / さっき have no kanji spelling to look up (or an unusual one), so they showed "no meaning found"."""
        words = _words("さっき食べた。")
        self.assertIn("a moment ago", words["さっき"]["meaning"])
        self.assertTrue(_words("もう食べた。")["もう"]["meaning"])

    def test_names_are_not_swallowed_by_a_merge(self):
        parsed = text_intake.parseSentence("田中さんはもうすぐ来る。", known=_NONE_KNOWN, names={})
        self.assertEqual([n["surface"] for n in parsed["names"]], ["田中"])
        self.assertIn("もう直ぐ", [w["lemma"] for w in parsed["words"]])


if __name__ == "__main__":
    unittest.main()
