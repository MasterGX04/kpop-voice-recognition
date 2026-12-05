import unittest

from core import connect_quiz, furigana


def _show(text):
    return "".join(f"{s['text']}[{s['ruby']}]" if s["ruby"] else s["text"] for s in furigana.rubySegments(text))


class FuriganaTests(unittest.TestCase):
    def test_okurigana_is_left_plain_and_only_the_kanji_get_kana(self):
        self.assertEqual(_show("朝ごはんを食べて学校に行く"), "朝[あさ]ごはんを食[た]べて学校[がっこう]に行[い]く")
        self.assertEqual(_show("安くておいしい"), "安[やす]くておいしい")
        self.assertEqual(_show("傘を持たないで出かけた"), "傘[かさ]を持[も]たないで出[で]かけた")

    def test_each_kanji_of_a_regular_compound_gets_its_own_kana(self):
        self.assertEqual(_show("十八歳以上の方に限ります。"), "十[じゅう]八[はち]歳[さい]以[い]上[じょう]の方[ほう]に限[かぎ]ります。")
        self.assertEqual(_show("入場は無料です。"), "入[にゅう]場[じょう]は無[む]料[りょう]です。")

    def test_a_reading_that_cannot_be_split_one_way_stays_one_block(self):
        self.assertEqual(_show("今日"), "今日[きょう]")          # jukujikun: no per-kanji reading exists
        self.assertEqual(_show("学校"), "学校[がっこう]")         # がく -> がっ: a sound change the dictionary splits cannot see

    def test_irregular_readings_come_from_the_tagger(self):
        self.assertEqual(_show("今日は暑いです。"), "今日[きょう]は暑[あつ]いです。")

    def test_kana_only_and_latin_text_get_no_ruby(self):
        self.assertEqual(_show("ありがとう Beautiful"), "ありがとう Beautiful")

    def test_the_text_is_never_changed_only_annotated(self):
        for item in connect_quiz.PICK_ITEMS + connect_quiz.JOIN_ITEMS:
            for key in ("a", "b"):
                self.assertEqual("".join(s["text"] for s in furigana.rubySegments(item[key])), item[key], item[key])

    def test_a_word_whose_kana_do_not_line_up_falls_back_to_the_whole_word(self):
        self.assertEqual(furigana._splitWord("食べる", "ぜんぜんちがう"), [("食べる", "ぜんぜんちがう")])

    def test_a_window_cut_through_a_word_keeps_the_text_but_drops_that_words_kana(self):
        text = "行き場を失って部屋を彷徨ってる"
        whole = furigana.rubySegments(text)
        cut = furigana.sliceSegments(whole, 0, text.index("彷") + 1)   # ends in the middle of 彷徨
        self.assertEqual("".join(s["text"] for s in cut), text[:text.index("彷") + 1])
        self.assertIsNone(cut[-1]["ruby"])                              # the half word has no kana
        self.assertEqual(cut[0]["ruby"], "ゆ")                           # whole words inside the window keep theirs
        self.assertEqual(furigana.sliceSegments(whole, 0, 5)[-1]["ruby"], "うしな")   # a cut between words changes nothing

    def test_connect_questions_carry_both_sentences(self):
        for mode in ("pick", "join"):
            q = connect_quiz.buildQuestion(mode)
            self.assertTrue(q["a"] and q["b"])


if __name__ == "__main__":
    unittest.main()
