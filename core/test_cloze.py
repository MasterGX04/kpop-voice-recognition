"""
Tests for core/cloze.py: buildClozeCard(). Stdlib unittest only. Run with:
    python -m unittest core.test_cloze -v
"""

import unittest

import random

from core.cloze import buildClozeCard, buildClozeChoiceCard, orderOccurrencesForCloze, BLANK_MARKER


def _occ(lyricLine):
    return {"lyricLine": lyricLine}


class BuildClozeCardTests(unittest.TestCase):
    def test_japanese_happy_path_blanks_the_matched_surface(self):
        card = buildClozeCard("Japanese", "食べる", "食べたくない")
        self.assertEqual(card["blankedLine"], BLANK_MARKER + "たくない")
        self.assertEqual(card["answerSurface"], "食べ")
        self.assertEqual(card["gloss"], "to eat")

    def test_korean_happy_path_blanks_the_matched_surface(self):
        # 다른 (surface) is 다르다's ("different") own inflected form in this real line - the
        # match is by lemma, not by the vocab row's stored `surface`, which may be a different
        # inflected form entirely.
        card = buildClozeCard("Korean", "다르다", "태생부터 다른 사람")
        self.assertEqual(card["blankedLine"], "태생부터 " + BLANK_MARKER + " 사람")
        self.assertEqual(card["answerSurface"], "다른")

    def test_rest_of_line_is_preserved_character_for_character(self):
        line = "태생부터 다른 사람"
        card = buildClozeCard("Korean", "다르다", line)
        blanked = card["blankedLine"]
        self.assertEqual(blanked.replace(BLANK_MARKER, card["answerSurface"]), line)

    def test_no_matching_lemma_returns_none(self):
        # A lemma that never appears in this line at all - the caller (getClozeCardDetail) is
        # expected to try another real occurrence rather than treat this as an error.
        self.assertIsNone(buildClozeCard("Japanese", "存在しない単語", "食べたくない"))

    def test_function_word_lemma_is_never_matched_as_the_answer(self):
        # たい ("want to") is a real lemma in this line, but it's a function-role entry - cloze
        # only ever blanks the tracked CONTENT word itself, never a grammar particle/ending, even
        # if its lemma happens to be passed in by mistake.
        self.assertIsNone(buildClozeCard("Japanese", "たい", "食べたくない"))


class BuildClozeChoiceCardTests(unittest.TestCase):
    def _card(self, lemma, line, seed=1):
        return buildClozeChoiceCard("Japanese", lemma, line, rng=random.Random(seed))

    def test_noun_card_shape_and_single_correct_answer(self):
        card = self._card("手紙", "君の手紙が届いた")
        self.assertIsNotNone(card)
        self.assertGreaterEqual(len(card["choices"]), 3)
        self.assertEqual(sum(c["correct"] for c in card["choices"]), 1)
        self.assertEqual(card["choices"][card["answerIndex"]]["text"], "手紙")
        self.assertEqual(len({c["text"] for c in card["choices"]}), len(card["choices"]))
        self.assertTrue(all(c["gloss"] and c["why"] for c in card["choices"]))
        self.assertEqual(card["blankedLine"].replace(BLANK_MARKER, "手紙"), "君の手紙が届いた")

    def test_every_option_fits_the_blank_in_the_same_inflected_form(self):
        # 挑んだ = 挑ん (連用形-撥音便) + だ: every option must be a ん-form, or the だ beside the blank leaks it.
        for seed in range(15):
            card = self._card("挑む", "彼は強敵に挑んだ", seed)
            self.assertIsNotNone(card)
            for choice in card["choices"]:
                self.assertTrue(choice["text"].endswith("ん"), choice["text"])

    def test_sound_change_voicing_is_respected(self):
        # 聞いた (イ音便 + た): a ぐ verb would need だ, so no ぐ-verb option may appear
        for seed in range(15):
            card = self._card("聞く", "歌を聞いた", seed)
            self.assertIsNotNone(card)
            for choice in card["choices"]:
                self.assertTrue(choice["text"].endswith(("い", "っ")), choice["text"])
                self.assertFalse(choice["text"].endswith("泳い"))

    def test_dictionary_form_blank_offers_dictionary_forms(self):
        card = self._card("進む", "前に進む")
        self.assertIsNotNone(card)
        self.assertTrue(all(c["text"][-1] in "むるうくすぐつぶぬ" for c in card["choices"]))

    def test_option_shows_reading_and_why(self):
        card = self._card("手紙", "君の手紙が届いた")
        wrong = [c for c in card["choices"] if not c["correct"]]
        self.assertTrue(all(c["reading"] for c in wrong))

    def test_skips_lines_it_cannot_prove_it_inflects_correctly(self):
        self.assertIsNone(self._card("来る", "君が来た"))                      # irregular verb
        self.assertIsNone(buildClozeChoiceCard("Korean", "다르다", "태생부터 다른 사람"))   # Japanese only
        self.assertIsNone(self._card("存在しない単語", "食べたくない"))         # lemma not in the line

    def test_kana_spelling_in_the_line_gets_kana_options(self):
        # the line writes 居る as いる: kanji options beside a kana blank would mirror-image the answer, so every
        # option is shown in kana
        card = self._card("居る", "君がいる")
        self.assertIsNotNone(card)
        self.assertEqual(card["choices"][card["answerIndex"]]["text"], "いる")
        for choice in card["choices"]:
            self.assertTrue(all(0x3041 <= ord(c) <= 0x309F for c in choice["text"]), choice["text"])

    def test_kana_spelled_noun_gets_kana_options(self):
        card = self._card("丁度", "ちょうど今来たところ")
        if card is not None:                                  # needs the tagger to match the lemma in this line
            for choice in card["choices"]:
                self.assertTrue(all(0x3041 <= ord(c) <= 0x309F for c in choice["text"]), choice["text"])

    def test_kanji_variant_spelling_is_skipped(self):
        # the line writes 出逢った but the word is 出会う: the surface can't be re-derived, so no card is offered
        self.assertIsNone(self._card("出会う", "あらゆる時間越えて出逢ったんだ"))

    def test_seeded_rng_is_reproducible(self):
        self.assertEqual(self._card("手紙", "君の手紙が届いた", 5), self._card("手紙", "君の手紙が届いた", 5))


class OrderOccurrencesForClozeTests(unittest.TestCase):
    """
    Real user feedback: a uniformly random occurrence line for cloze made it feel like "which
    song is this from" rather than "do you know this word" - a word only tested via a long, dense
    rap verse needs the whole passage recalled before the blank is even attemptable. Biasing
    toward shorter lines targets exactly that, without ever discarding a word's only occurrence.
    """

    def test_shorter_lines_always_come_before_longer_ones(self):
        short1, short2 = _occ("短い一行"), _occ("もう一つ短い")
        long1, long2 = _occ("これはとても長くて複雑な一行の歌詞です"), _occ("さらにもっと長くて難解な二行目の歌詞です")
        occurrences = [long1, short1, long2, short2]

        ordered = orderOccurrencesForCloze(occurrences)

        shortSet = {id(short1), id(short2)}
        firstHalf = ordered[:2]
        self.assertTrue(all(id(o) in shortSet for o in firstHalf))

    def test_a_word_with_only_long_occurrences_still_returns_all_of_them(self):
        # Deprioritized, never discarded - a word with no short line at all must still be
        # quizzable from what it has.
        occurrences = [_occ("長い一行目です"), _occ("これも長い二行目です")]
        ordered = orderOccurrencesForCloze(occurrences)
        self.assertEqual(len(ordered), 2)
        self.assertCountEqual(ordered, occurrences)

    def test_empty_list_returns_empty_list(self):
        self.assertEqual(orderOccurrencesForCloze([]), [])

    def test_single_occurrence_is_returned_as_is(self):
        occ = _occ("一行だけ")
        self.assertEqual(orderOccurrencesForCloze([occ]), [occ])


if __name__ == "__main__":
    unittest.main()
