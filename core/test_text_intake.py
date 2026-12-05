import unittest

from core import text_intake as mi


def _known(**status):
    return {"status": status, "kanji": set()}


def _byLemma(parsed):
    return {w["lemma"]: w for w in parsed["words"]}


class NormalizeTests(unittest.TestCase):
    def test_chinese_form_is_mapped_and_reported(self):
        text, changes = mi.normalizeText("晚夏おしゃれ")
        self.assertEqual(text, "晩夏おしゃれ")
        self.assertEqual(changes, [{"index": 0, "from": "晚", "to": "晩"}])

    def test_plain_text_unchanged(self):
        text, changes = mi.normalizeText("夏のままで")
        self.assertEqual((text, changes), ("夏のままで", []))


class PoeticSentenceTests(unittest.TestCase):
    def setUp(self):
        self.parsed = mi.parseSentence("夏のままで、秋をひとしずく", known=_known(侭="known"), names={})
        self.words = _byLemma(self.parsed)

    def test_words_in_sentence_order_without_particles(self):
        self.assertEqual([w["lemma"] for w in self.parsed["words"]], ["夏", "侭", "秋", "一雫"])

    def test_known_vs_new(self):
        self.assertEqual(self.words["侭"]["status"], "known")
        self.assertEqual({k: v["status"] for k, v in self.words.items() if k != "侭"},
                         {"夏": "new", "秋": "new", "一雫": "new"})
        self.assertEqual([w["lemma"] for w in mi.newCandidates(self.parsed)], ["夏", "秋", "一雫"])

    def test_readings_and_meaning(self):
        self.assertEqual(self.words["夏"]["reading"], "なつ")
        self.assertEqual(self.words["秋"]["reading"], "あき")
        self.assertEqual(self.words["一雫"]["reading"], "ひとしずく")
        self.assertEqual(self.words["夏"]["meaning"], ["summer"])
        self.assertEqual(self.words["夏"]["category"], "kunyomi")

    def test_chunks_cover_the_sentence(self):
        self.assertEqual([c["surface"] for c in self.parsed["chunks"]], ["夏の", "ままで", "秋を", "ひとしずく"])


class CreditLineTests(unittest.TestCase):
    def setUp(self):
        # Typed with the Chinese 晚, as the user actually did.
        self.parsed = mi.parseSentence("田中里奈さん、ゆべしさんほか 晚夏おしゃれ実例", known=_known(他="known"), names={})
        self.words = _byLemma(self.parsed)

    def test_variant_fixed_so_the_word_is_read(self):
        self.assertEqual(len(self.parsed["changes"]), 1)
        self.assertEqual(self.words["晩夏"]["reading"], "ばんか")
        self.assertEqual(self.words["晩夏"]["meaning"], ["late summer"])
        self.assertEqual(self.words["晩夏"]["category"], "onyomi")

    def test_names_and_suffix_are_not_card_candidates(self):
        self.assertNotIn("田中", self.words)            # the tokens of a name are not words
        self.assertNotIn("里奈", self.words)
        self.assertEqual(self.words["さん"]["kind"], "suffix")
        self.assertEqual(self.words["さん"]["count"], 2)
        candidates = {w["lemma"] for w in mi.newCandidates(self.parsed)}
        self.assertEqual(candidates, {"晩夏", "御洒落", "実例"})

    def test_known_word_is_flagged(self):
        self.assertEqual(self.words["他"]["status"], "known")

    def test_handle_before_honorific_is_warned(self):
        warnings = self.parsed["warnings"]
        self.assertEqual([(w["type"], w["text"]) for w in warnings], [("possibleName", "ゆべし")])

    def test_no_warning_for_normal_text(self):
        self.assertEqual(mi.parseSentence("夏のままで、秋をひとしずく", known=_known(), names={})["warnings"], [])


def _nameRows(parsed):
    return [(n["surface"], n["reading"], n["status"], n["source"]) for n in parsed["names"]]


class NameTests(unittest.TestCase):
    def _parse(self, text, saved=None):
        return mi.parseSentence(text, known=_known(), names=saved or {})

    def test_surname_and_given_name_become_one_name_with_a_guessed_reading(self):
        parsed = self._parse("田中里奈さん")
        self.assertEqual(_nameRows(parsed), [("田中里奈", "たなか りな", "guess", "honorific")])   # surname and given name apart
        self.assertEqual([w["lemma"] for w in parsed["words"]], ["さん"])

    def test_tagged_names_without_an_honorific(self):
        parsed = self._parse("直井怜と中村一葉が話した")
        self.assertEqual([(n["surface"], n["source"]) for n in parsed["names"]],
                         [("直井怜", "tagger"), ("中村一葉", "tagger")])
        self.assertEqual([w["lemma"] for w in parsed["words"]], ["話す"])

    def test_name_before_an_honorific_that_the_tagger_calls_a_place(self):
        # 湊崎 is tagged as a place and 紗夏 as two ordinary words - the honorific still marks the whole run as a name
        parsed = self._parse("湊崎紗夏さん")
        self.assertEqual([(n["surface"], n["source"]) for n in parsed["names"]], [("湊崎紗夏", "honorific")])

    def test_kana_handle_the_tagger_splits_into_junk(self):
        parsed = self._parse("ゆべしさんほか")
        self.assertEqual(_nameRows(parsed)[0][:2], ("ゆべし", "ゆべし"))

    def test_plain_words_before_an_honorific_are_not_names(self):
        parsed = self._parse("お母さんが来た")
        self.assertEqual(parsed["names"], [])
        self.assertIn("母", [w["lemma"] for w in parsed["words"]])

    def test_saved_name_uses_the_learners_reading_and_wins_over_the_tagger(self):
        saved = {"名井南": {"reading": "みょうい みな", "note": "Mina"}}
        parsed = self._parse("名井南さんが来た", saved)
        self.assertEqual(_nameRows(parsed), [("名井南", "みょうい みな", "saved", "saved")])
        self.assertEqual(parsed["names"][0]["note"], "Mina")

    def test_saved_name_the_tagger_cannot_find_is_recognised_in_new_text(self):
        saved = {"高巻杏": {"reading": "たかまき あん", "note": ""}}
        parsed = self._parse("高巻杏に会った", saved)       # the tagger shreds 高巻杏 into 高 / 巻 / 杏
        self.assertEqual(_nameRows(parsed), [("高巻杏", "たかまき あん", "saved", "saved")])
        self.assertEqual([w["lemma"] for w in parsed["words"]], ["会う"])

    def test_saved_name_must_sit_on_token_boundaries(self):
        parsed = self._parse("夏の日", {"夏の": {"reading": "なつの", "note": ""}})     # 夏の is two tokens: fine
        self.assertEqual(len(parsed["names"]), 1)
        parsed = self._parse("真夏", {"夏": {"reading": "なつ", "note": ""}})            # 夏 inside the word 真夏: not a name
        self.assertEqual(parsed["names"], [])

    def test_repeated_name_is_counted_once(self):
        parsed = self._parse("田中君が来た。田中君も笑った")
        self.assertEqual([(n["surface"], n["count"]) for n in parsed["names"]], [("田中", 2)])

    def test_kun_after_a_saved_name_the_tagger_does_not_know(self):
        parsed = self._parse("ゆべし君が来た", {"ゆべし": {"reading": "ゆべし", "note": ""}})
        kun = next(w for w in parsed["words"] if w["lemma"] == "君(くん)")
        self.assertEqual((kun["kind"], kun["reading"]), ("suffix", "くん"))


class MangaTextTests(unittest.TestCase):
    def test_multi_line_casual_speech_parses(self):
        # A pasted manga bubble: line breaks, casual endings, a katakana sound effect.
        parsed = mi.parseSentence("おい、待てよ！\nドキドキ…まだ諦めてねえぞ", known=_known(), names={})
        lemmas = [w["lemma"] for w in parsed["words"]]
        self.assertEqual(lemmas, ["おい", "待つ", "未だ", "諦める"])
        self.assertEqual(_byLemma(parsed)["諦める"]["reading"], "あきらめる")
        self.assertNotIn("ドキドキ", lemmas)          # katakana-only words are not offered as cards (same rule as lyrics)


class KunKimiTests(unittest.TestCase):
    def test_pronoun_after_a_common_noun_is_a_word(self):
        parsed = mi.parseSentence("明日君に会いたい", known=_known(), names={})
        kimi = _byLemma(parsed)["君"]
        self.assertEqual((kimi["kind"], kimi["reading"]), ("word", "きみ"))
        gloss = {c["head"]["surface"]: c["head"]["gloss"] for c in parsed["chunks"]}["君"]
        self.assertIn("you", gloss)

    def test_honorific_after_a_name_is_a_suffix(self):
        parsed = mi.parseSentence("田中君が来た", known=_known(), names={})
        kun = _byLemma(parsed)["君(くん)"]
        self.assertEqual((kun["kind"], kun["reading"]), ("suffix", "くん"))
        self.assertNotIn("君(くん)", [w["lemma"] for w in mi.newCandidates(parsed)])
        self.assertIn("kun", [e["gloss"] for e in parsed["chunks"][0]["tail"]][0])


class StatusTests(unittest.TestCase):
    def test_learning_and_queued_pass_through(self):
        parsed = mi.parseSentence("夏と秋", known=_known(夏="learning", 秋="queued"))
        self.assertEqual({w["lemma"]: w["status"] for w in parsed["words"]}, {"夏": "learning", "秋": "queued"})
        self.assertEqual(mi.newCandidates(parsed), [])

    def test_default_reads_the_real_db_without_error(self):
        parsed = mi.parseSentence("夏のままで")
        self.assertIn(parsed["words"][0]["status"], ("new", "known", "learning", "queued"))


if __name__ == "__main__":
    unittest.main()
