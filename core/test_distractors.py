import random
import unittest

from core import distractors
from core.distractors import buildDistractors


def _rng(seed=1):
    return random.Random(seed)


class MoraHelperTests(unittest.TestCase):
    def test_moras_keep_digraphs_and_sokuon(self):
        self.assertEqual(distractors._moras("きょうかっしゃ"), ["きょ", "う", "か", "っ", "しゃ"])

    def test_long_vowel_shortened_and_added(self):
        out = dict(distractors._longVowelCandidates("とうきょう"))
        self.assertIn("ときょう", out)               # う after と dropped
        self.assertTrue(any(c.startswith("とう") and c != "とうきょう" for c in out))   # a vowel lengthened
        self.assertFalse(any("ああ" in c or "うう" in c.replace("とう", "と") for c in out))  # no noise like ふうたり
        self.assertTrue(all(why.startswith("long vowel") for why in out.values()))

    def test_sokuon_dropped_and_added(self):
        out = dict(distractors._sokuonCandidates("がっこう"))
        self.assertIn("がこう", out)
        self.assertNotIn("がっっこう", out)
        self.assertIn("がくこう", out)                # っ read in full
        self.assertIn("がっこう", dict(distractors._sokuonCandidates("がくこう")))   # merge applied where it can happen
        self.assertEqual(distractors._sokuonCandidates("かぷ"), [])                  # never a bare insertion

    def test_voicing_toggles_non_initial_mora_only(self):
        out = dict(distractors._voicingCandidates("かたな"))
        self.assertIn("かだな", out)
        self.assertTrue(all(c.startswith("か") and c.endswith("な") for c in out))   # first and last mora untouched


class ReadingKindTests(unittest.TestCase):
    def test_other_onyomi_is_offered_and_answer_excluded(self):
        # 生活 = せいかつ; 生 also reads しょう
        got = buildDistractors("reading", "Japanese", "せいかつ", {"surface": "生活"}, n=20, rng=_rng(),
                               strategies=("kanjiReading",))
        texts = [d["text"] for d in got]
        self.assertIn("しょうかつ", texts)
        self.assertNotIn("せいかつ", texts)

    def test_kun_reading_swap_with_okurigana_kept(self):
        got = buildDistractors("reading", "Japanese", "いどむ", {"surface": "挑む"}, n=20, rng=_rng(),
                               strategies=("kanjiReading",))
        texts = [d["text"] for d in got]
        self.assertIn("ちょうむ", texts)            # 挑 read as on'yomi with the okurigana む kept

    def test_real_alternate_reading_of_same_surface_is_rejected(self):
        # 日本 is both にほん and にっぽん, so neither may appear as a "wrong" answer for the other
        for answer, other in (("にほん", "にっぽん"), ("にっぽん", "にほん")):
            got = buildDistractors("reading", "Japanese", answer, {"surface": "日本"}, n=30, rng=_rng())
            self.assertNotIn(other, [d["text"] for d in got])

    def test_native_kun_words_never_get_a_fake_added_long_vowel(self):
        # あまえいる / かおうり read as obvious fakes; a long vowel is only added inside on'yomi words
        for surface, reading in (("甘える", "あまえる"), ("香り", "かおり"), ("聞く", "きく")):
            got = buildDistractors("reading", "Japanese", reading, {"surface": surface}, n=30, rng=_rng(),
                                   strategies=("longVowel",))
            self.assertFalse([d for d in got if d["why"] == "long vowel added"], surface)
        added = buildDistractors("reading", "Japanese", "とし", {"surface": "都市"}, n=30, rng=_rng(),
                                 strategies=("longVowel",))
        self.assertTrue([d for d in added if d["why"] == "long vowel added"])   # on'yomi words still get them

    def test_naive_reading_glues_per_kanji_readings_and_keeps_okurigana(self):
        got = {d["text"] for d in buildDistractors("reading", "Japanese", "がんばる", {"surface": "頑張る"}, n=30,
                                                   rng=_rng(), strategies=("naiveReading",))}
        self.assertIn("がんちょうる", got)       # 頑 ガン + 張 チョウ + the written okurigana る
        self.assertIn("がんはる", got)           # 頑 ガン + 張 は.る
        self.assertNotIn("がんばる", got)        # never the answer

    def test_similar_sound_swaps_one_mora_for_a_close_one(self):
        # 覚悟 (かくご) has no other readings and no glue combos, so this is what gives it options at all
        got = dict(distractors._similarSoundCandidates("覚悟", "かくご"))
        self.assertIn("かくど", got)    # ご -> ど: close consonant (g/d)
        self.assertIn("たくご", got)    # か -> た: close consonant (k/t)
        self.assertIn("かこご", got)    # く -> こ: close vowel (u/o)
        self.assertNotIn("かくご", got)
        for text in got:
            self.assertEqual(len(distractors._moras(text)), 3)          # exactly one mora changed, none added/dropped
            self.assertTrue(all(0x3041 <= ord(c) <= 0x309F for c in text), text)

    def test_similar_sound_leaves_okurigana_and_long_vowels_alone(self):
        for text, _ in distractors._similarSoundCandidates("甘える", "あまえる"):
            self.assertTrue(text.endswith("える"), text)               # the written okurigana never changes
        for text, _ in distractors._similarSoundCandidates("東京", "とうきょう"):
            self.assertEqual(text[1], "う")                              # the second half of the long vowel stays
        self.assertEqual(distractors._similarSoundCandidates("ー", "ー"), [])

    def test_similar_sound_swaps_the_small_kana_of_a_digraph(self):
        got = dict(distractors._similarSoundCandidates("社", "しゃ"))
        self.assertEqual(set(got), {"しゅ", "しょ"})

    def test_kakugo_now_gets_a_full_question(self):
        got = buildDistractors("reading", "Japanese", "かくご", {"surface": "覚悟"}, n=3, rng=_rng())
        self.assertEqual(len(got), 3)
        self.assertNotIn("かくご", [d["text"] for d in got])
        self.assertTrue(any(d["strategy"] == "similarSound" for d in got))

    def test_no_duplicates_no_answer_and_why_present(self):
        got = buildDistractors("reading", "Japanese", "ぎゅうにゅう", {"surface": "牛乳"}, n=6, rng=_rng())
        texts = [d["text"] for d in got]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertNotIn("ぎゅうにゅう", texts)
        self.assertTrue(all(d["why"] and d["strategy"] for d in got))

    def test_katakana_answer_is_normalised(self):
        got = buildDistractors("reading", "Japanese", "セイカツ", {"surface": "生活"}, n=20, rng=_rng(),
                               strategies=("kanjiReading",))
        self.assertIn("しょうかつ", [d["text"] for d in got])

    def test_seeded_rng_is_reproducible(self):
        a = buildDistractors("reading", "Japanese", "べんきょう", {"surface": "勉強"}, n=3, rng=_rng(7))
        b = buildDistractors("reading", "Japanese", "べんきょう", {"surface": "勉強"}, n=3, rng=_rng(7))
        self.assertEqual(a, b)


class WordKindTests(unittest.TestCase):
    def _words(self, lemma, n=3, seed=1, **kw):
        return buildDistractors("word", "Japanese", lemma, n=n, rng=_rng(seed), **kw)

    def test_basic_shape_and_exclusions(self):
        for lemma in ("挑む", "手紙", "勉強"):
            got = self._words(lemma, n=3)
            texts = [d["text"] for d in got]
            self.assertEqual(len(texts), 3, lemma)
            self.assertEqual(len(set(texts)), 3)
            for t in texts:
                self.assertNotIn(lemma, t)
                self.assertNotIn(t, lemma)
            self.assertTrue(all(d["reading"] and d["gloss"] and d["why"] for d in got))

    def test_same_part_of_speech_and_similar_length(self):
        pool = {w["lemma"]: w for w in distractors._getPool()["words"]}
        self.assertEqual(distractors._posClass(["noun or participle which takes the aux. verb suru",
                                                "suru verb - included"]), "noun")   # 伝聞 is not a verb
        self.assertEqual(distractors._posClass(["noun or participle which takes the aux. verb suru",
                                                "suru verb - included", "intransitive verb"]), "noun")  # 直進
        self.assertEqual(distractors._posClass(["Godan verb with 'ku' ending", "transitive verb"]), "verb")
        for lemma, pos in (("進む", "verb"), ("聞く", "verb"), ("手紙", "noun"), ("美しい", "i-adj")):
            for d in self._words(lemma, n=10):
                self.assertEqual(pool[d["text"]]["pos"], pos, (lemma, d))
                self.assertLessEqual(abs(len(d["text"]) - len(lemma)), 2)

    def test_shared_kanji_strategy_uses_a_kanji_from_the_answer(self):
        got = self._words("思う", n=5, strategies=("sharedKanji",))
        self.assertTrue(got)
        self.assertTrue(all("思" in d["text"] for d in got))

    def test_pos_level_strategy_matches_part_of_speech(self):
        got = self._words("進む", n=5, strategies=("posLevel",))
        self.assertTrue(got)
        pool = distractors._getPool()["words"]
        byLemma = {w["lemma"]: w for w in pool}
        self.assertTrue(all(byLemma[d["text"]]["pos"] == "verb" for d in got))

    def test_why_note_never_says_around_none(self):
        for lemma in ("鼓動", "手紙", "進む", "覚悟"):
            for d in self._words(lemma, n=10, strategies=("posLevel",)):
                self.assertNotIn("None", d["why"], (lemma, d))

    def test_validity_guard_drops_synonyms(self):
        # 本 (book) and 書物 are both "book": the guard must never offer one as a wrong answer for the other
        for d in self._words("本", n=20):
            self.assertFalse(set(d["gloss"]) & {"book"}, d)

    def test_homophones_are_opt_in(self):
        default = [d["strategy"] for d in self._words("橋", n=20)]
        self.assertNotIn("homophone", default)
        # 橋 / 箸 / 端 all read はし
        got = self._words("橋", n=10, strategies=("homophone",))
        self.assertTrue(got)
        self.assertTrue(all(d["reading"] == "はし" for d in got))

    def test_thin_pool_returns_fewer_not_junk(self):
        got = buildDistractors("word", "Japanese", "橋", n=50, rng=_rng(), strategies=("homophone",))
        self.assertLess(len(got), 50)
        self.assertEqual(len({d["text"] for d in got}), len(got))

    def test_seeded_rng_is_reproducible(self):
        self.assertEqual(self._words("手紙", seed=3), self._words("手紙", seed=3))


class GuardRailTests(unittest.TestCase):
    def test_non_japanese_and_zero_n_return_empty(self):
        self.assertEqual(buildDistractors("word", "Korean", "사랑"), [])
        self.assertEqual(buildDistractors("word", "Japanese", "手紙", n=0), [])

    def test_unknown_kind_or_strategy_raises(self):
        with self.assertRaises(ValueError):
            buildDistractors("nope", "Japanese", "手紙")
        with self.assertRaises(ValueError):
            buildDistractors("word", "Japanese", "手紙", strategies=("bogus",))


if __name__ == "__main__":
    unittest.main()
