"""
Tests for core/japanese_utils.py's romaji/hiragana reading conversion, focused on the
macron-Hepburn romaji change (kanjiLineToReading: "romaji" now collapses a genuine chouonpu
long vowel into a single ā/ī/ū/ē/ō instead of the ambiguous "ou"-vs-"oo" digraph spelling).

Stdlib unittest only, matching core/test_kanji_reference.py's style. Run with:
    python -m unittest core.test_japanese_utils -v
"""

import unittest

from core.japanese_utils import kanjiLineToReading


class MacronRomajiTests(unittest.TestCase):
    def test_ou_style_long_vowel_gets_a_macron(self):
        # 東京 - the chouonpu comes from the more common "ou" digraph spelling.
        self.assertEqual(kanjiLineToReading("東京", "romaji"), "tōkyō")

    def test_oo_style_long_vowel_also_gets_the_same_macron(self):
        # 遠く - the chouonpu here comes from the rarer "oo" digraph spelling (とおく, not とうく) -
        # must collapse to the identical ō as the "ou" case above, since they're the same sound.
        self.assertEqual(kanjiLineToReading("遠く", "romaji"), "tōku")

    def test_short_long_vowel_word_gets_a_macron(self):
        self.assertEqual(kanjiLineToReading("そう", "romaji"), "sō")

    def test_ei_long_vowel_also_gets_a_macron(self):
        # 先生 - a long e written as えい (not a chouonpu at all in the dictionary spelling), but
        # UniDic's phonetic `pron` reading marks it as an actual long vowel too (センセー) - same
        # sound, so it gets the same macron treatment as ー-based long vowels.
        self.assertEqual(kanjiLineToReading("先生", "romaji"), "sensē")

    def test_sokuon_consonant_doubling_is_unaffected(self):
        # 学校 has both a real chouonpu (こ->こう, collapses to ō) AND an unrelated doubled
        # CONSONANT from the small っ (がっこう -> "gakkou", the "kk") - only the vowel doublet
        # should collapse; the consonant doubling must survive untouched.
        self.assertEqual(kanjiLineToReading("学校", "romaji"), "gakkō")

    def test_two_distinct_morae_that_merely_look_similar_are_not_collapsed(self):
        # 思う (omou) and 追う (ou) each end in a genuine two-mora "vowel + u" sequence, NOT a
        # chouonpu long vowel - confirmed via testing that UniDic's `pron` never marks these with
        # "ー" (unlike a real long vowel), so pykakasi romanizes them as two DIFFERENT adjacent
        # vowel letters that must NOT be merged into a macron.
        self.assertEqual(kanjiLineToReading("思う", "romaji"), "omou")
        self.assertEqual(kanjiLineToReading("追う", "romaji"), "ou")

    def test_hiragana_output_is_unaffected_by_the_macron_change(self):
        # The macron collapsing is a romaji-only concern - hiragana output must keep showing the
        # real, conventional kana spelling (とうきょう), never a macron (not valid kana at all).
        self.assertEqual(kanjiLineToReading("東京", "hiragana"), "とうきょう")
        # とうく, not the real orthographic とおく - a pre-existing simplification unrelated to
        # this change (_expandLongVowelMark defaults to the far more common "u"-row spelling for
        # an o-class chouonpu; see its own docstring).
        self.assertEqual(kanjiLineToReading("遠く", "hiragana"), "とうく")

    def test_ordinary_line_without_long_vowels_is_unaffected(self):
        self.assertEqual(kanjiLineToReading("見透かす気持ちを", "romaji"), "misukasu kimochi o")

    def test_sokuon_split_across_a_token_boundary_still_geminates(self):
        # fugashi splits あって into two tokens, あっ + て - a naively-inserted word-boundary
        # space between them breaks kakasi's gemination (it needs the consonant immediately
        # after the sokuon), mis-romanizing it as literal "atsu te" instead of "atte".
        self.assertEqual(kanjiLineToReading("あっても", "romaji"), "atte mo")

    def test_sokuon_within_a_single_token_is_unaffected(self):
        # たった is tokenized as one word, so this must keep working the same as before.
        self.assertEqual(kanjiLineToReading("たった", "romaji"), "tatta")

    def test_watashi_reading_override(self):
        # UniDic's default reading for 私 is the formal watakushi, not the near-universal
        # watashi lyrics actually use - see _READING_OVERRIDES.
        self.assertEqual(kanjiLineToReading("私", "romaji"), "watashi")
        self.assertEqual(kanjiLineToReading("私たち", "romaji"), "watashi tachi")

    def test_sabishii_is_sung_samishii(self):
        # TWICE "Funny Valentine": 寂しくしないで is sung samishiku; UniDic says sabishiku.
        self.assertEqual(kanjiLineToReading("寂しくしないで", "romaji"), "samishiku shi nai de")
        self.assertEqual(kanjiLineToReading("寂しい", "hiragana"), "さみしい")
        self.assertEqual(kanjiLineToReading("寂しさ", "hiragana").replace(" ", ""), "さみしさ")

    def test_ashita_reading_override(self):
        # Real bug report: 明日への衝動 romanized as "asu e no shōdō" - UniDic's default reading
        # for 明日 is the more formal/literary あす, not the near-universal casual あした lyrics
        # actually use. 明日香 ("Asuka", a name) tokenizes as one fused, differently-spelled token
        # and must be unaffected.
        self.assertEqual(kanjiLineToReading("明日への衝動", "romaji"), "ashita e no shōdō")
        self.assertEqual(kanjiLineToReading("明日香", "romaji"), "asuka")

    def test_old_form_kanji_reads_like_modern_form(self):
        # BTS lyric uses kyuujitai 觸 - unknown to UniDic, it used to romanize as "shoku re ta".
        self.assertEqual(kanjiLineToReading("觸れた", "romaji"), kanjiLineToReading("触れた", "romaji"))
        self.assertEqual(kanjiLineToReading("觸れた", "romaji"), "fure ta")

    def test_kokoro_suffix_after_a_katakana_loanword_is_not_shin(self):
        # Real bug report: ファイティング心 ("fighting spirit") romanized 心 as "shin" (on'yomi),
        # not the native "gokoro" (kun'yomi, rendaku'd) a hybrid loanword+心 coinage actually
        # takes. Confirmed via testing this is a genuine UniDic ambiguity, not a labeling error in
        # the lyrics: 心 as a bound suffix (接尾辞) not already in UniDic's fixed compound
        # dictionary reads しん regardless of whether the whole compound is really Sino-Japanese
        # (好奇心) or a native/hybrid coinage (ファイティング心) - the preceding word's script
        # (katakana = loanword, never genuinely Sino-Japanese) is the deciding signal here.
        self.assertEqual(
            kanjiLineToReading("弱さとファイティング心で 強さをゲット重ねたら", "romaji"),
            "yowa sa to faiteingu gokoro de tsuyo sa o getto kasane tara",
        )

    def test_kokoro_suffix_after_kanji_stays_onyomi_shin(self):
        # 好奇心 (kōkishin, "curiosity") is a genuine Sino-Japanese compound that happens to hit
        # the exact same 接尾辞 code path as ファイティング心 (好奇 isn't in UniDic's fixed
        # whole-word dictionary as a single 好奇心 token) - must NOT be overridden to "gokoro".
        self.assertEqual(kanjiLineToReading("好奇心", "romaji"), "kōki shin")

    def test_embedded_english_doubled_vowel_is_not_macronized(self):
        # Real bug report: an English word/interjection sitting in the same lyric line as
        # Japanese text (e.g. "Ooh yeah") got its own "oo" collapsed into a macron the same as a
        # real chouonpu, since the macron-collapse used to run on the whole joined romaji string
        # rather than only the chunks kakasi actually converted FROM Japanese script.
        self.assertEqual(kanjiLineToReading("Good morning", "romaji"), "Good morning")
        self.assertEqual(kanjiLineToReading("Cool", "romaji"), "Cool")
        self.assertEqual(kanjiLineToReading("好きだよ Ooh yeah", "romaji"), "suki da yo Ooh yeah")

    def test_japanese_macron_still_applies_next_to_untouched_english(self):
        self.assertEqual(kanjiLineToReading("東京 Good", "romaji"), "tōkyō Good")

    def test_kokoro_as_a_full_fixed_compound_is_unaffected(self):
        # 遊び心/女心/親心 are already correct straight from UniDic's dictionary as single fused
        # tokens (not the 心-as-接尾辞 path at all) - confirms the override doesn't need to (and
        # doesn't) touch these.
        self.assertEqual(kanjiLineToReading("遊び心", "romaji"), "asobigokoro")
        self.assertEqual(kanjiLineToReading("女心", "romaji"), "onnagokoro")


if __name__ == "__main__":
    unittest.main()


class ContextReadingTests(unittest.TestCase):
    def test_nanika_not_nanka(self):
        self.assertEqual(kanjiLineToReading("何か足りない", "hiragana"), "なに か たり ない")

    def test_nan_before_a_counter_or_a_t_d_n_sound(self):
        for text, want in (("何人", "なん にん"), ("何度", "なん ど"), ("何回", "なん かい"), ("何歳", "なん さい"),
                           ("何時", "なん じ"), ("何だ", "なん だ"), ("何で", "なん で"), ("何て", "なん て"),
                           ("何の", "なん の"), ("何と", "なん と"), ("何だか", "なん だ か"), ("何でも", "なん で も"),
                           ("何なら", "なん なら"), ("何です", "なん です")):
            self.assertEqual(kanjiLineToReading(text, "hiragana"), want, text)

    def test_nani_before_other_particles_verbs_and_on_its_own(self):
        for text, want in (("何を", "なに お"), ("何が", "なに が"), ("何も", "なに も"), ("何か", "なに か"),
                           ("何から", "なに から"), ("何に", "なに に"), ("何より", "なに より"),
                           ("何してる", "なに し てる"), ("何", "なに")):
            self.assertEqual(kanjiLineToReading(text, "hiragana"), want, text)

    def test_nani_at_the_end_of_a_phrase_or_line(self):
        self.assertEqual(kanjiLineToReading("君が何 だ", "hiragana"), "きみ が なに だ")      # a space after 何 ends the phrase
        self.assertEqual(kanjiLineToReading("何？", "hiragana"), "なに？")

    def test_nani_compounds_that_are_not_counters(self):
        self.assertEqual(kanjiLineToReading("何者", "romaji"), "nanimono")
        self.assertTrue(kanjiLineToReading("何色", "hiragana").startswith("なに"))      # 色 is not a counter

    def test_shita_after_no(self):
        self.assertEqual(kanjiLineToReading("太陽の下で", "hiragana"), "たいよう の した で")

    def test_other_shita_readings_unchanged(self):
        self.assertEqual(kanjiLineToReading("下手", "hiragana"), "へた")


class KimiNotKunTests(unittest.TestCase):
    def test_kimi_after_any_word_is_kimi_not_kun(self):
        # UniDic tags 君 as the suffix -くん whenever a noun precedes it, with no space or line break to give it away
        self.assertEqual(kanjiLineToReading("今君", "hiragana"), "いま きみ")
        self.assertEqual(kanjiLineToReading("僕君", "hiragana"), "ぼく きみ")
        self.assertEqual(kanjiLineToReading("愛してる君", "hiragana"), "あいし てる きみ")
        self.assertEqual(kanjiLineToReading("君", "hiragana"), "きみ")
        self.assertEqual(kanjiLineToReading("今君と", "romaji"), "ima kimi to")

    def test_kun_never_appears_for_the_character_on_its_own(self):
        for text in ("今君", "ジミン君", "僕君が", "あの君は"):
            self.assertNotIn("くん", kanjiLineToReading(text, "hiragana"), text)
            self.assertNotIn("kun", kanjiLineToReading(text, "romaji"), text)

    def test_compounds_with_the_character_are_unaffected(self):
        self.assertNotEqual(kanjiLineToReading("君臨", "hiragana"), "きみ りん")

    def test_kun_only_right_after_a_personal_name(self):
        # magazine text: the honorific. UniDic tags 君 as a suffix after any noun, so only a 人名 token counts.
        self.assertEqual(kanjiLineToReading("田中君", "hiragana"), "たなか くん")
        self.assertEqual(kanjiLineToReading("山田太郎君が", "hiragana"), "やまだ たろう くん が")
        self.assertEqual(kanjiLineToReading("明日君", "hiragana"), "あした きみ")      # a common noun, not a name
        self.assertEqual(kanjiLineToReading("田中 君", "hiragana"), "たなか きみ")      # whitespace: not attached


    """TWICE "Doughnut": after "Feeling" + a line break MeCab tagged 君 as the name suffix -くん, so 君を showed as くん."""

    def test_pronoun_after_a_line_break_is_kimi(self):
        self.assertEqual(kanjiLineToReading("Feeling\n君を好きになって", "hiragana"), "Feeling きみ お すき に なって")

    def test_pronoun_after_a_space_is_kimi(self):
        self.assertTrue(kanjiLineToReading("Feeling 君を", "hiragana").endswith("きみ お"))

    def test_karaoke_syllables_for_the_real_card(self):
        from core.karaoke_timing import timeLine
        r = timeLine("クルクル巡る Feeling\n君を好きになって", "Japanese", 100, 400, [], None, unit="syllable")
        kimi = next(p for p in r["pieces"] if p["isWord"] and p["text"] == "君を")
        self.assertEqual([s["label"] for s in kimi["syllables"]], ["き", "み", "お"])


class NakaJuuChuuTests(unittest.TestCase):
    """中 after a place / time span / body noun is じゅう ("all over"), after an action noun ちゅう ("during")."""

    def test_juu_after_body_place_and_time(self):
        for text, want in (("体中が熱く", "からだ じゅう が あつく"), ("世界中", "せかい じゅう"), ("一日中", "いち にち じゅう"),
                           ("今日中に", "きょう じゅう に"), ("家中", "いえじゅう"), ("国中", "くにじゅう")):
            self.assertEqual(kanjiLineToReading(text, "hiragana"), want, text)

    def test_chuu_and_naka_are_untouched(self):
        self.assertEqual(kanjiLineToReading("会議中", "hiragana"), "かいぎ ちゅう")
        self.assertEqual(kanjiLineToReading("夢中", "hiragana"), "むちゅう")
        self.assertEqual(kanjiLineToReading("午前中", "hiragana"), "ごぜん ちゅう")
        self.assertEqual(kanjiLineToReading("心の中", "hiragana"), "こころ の なか")
        self.assertEqual(kanjiLineToReading("体重", "hiragana"), "たいじゅう")

    def test_bare_se_is_yo_but_compounds_keep_their_readings(self):
        self.assertEqual(kanjiLineToReading("世界の平和 世の秩序", "hiragana"), "せかい の へいわ よ の ちつじょ")
        for text, want in (("世界", "せかい"), ("世代", "せだい"), ("来世", "らいせ"), ("この世", "このよ"), ("世の中", "よのなか")):
            self.assertEqual(kanjiLineToReading(text, "hiragana"), want, text)


class SobaReadingTests(unittest.TestCase):
    def test_bare_gawa_opening_a_phrase_or_after_no_is_soba(self):
        # UniDic reads the lone token 側 ガワ; "beside you" lyrics (側にいて, TWICE "Do Not Touch" の側で) want そば.
        self.assertEqual(kanjiLineToReading("側にいて", "romaji"), "soba ni i te")
        self.assertIn("soba de", kanjiLineToReading("高貴なJewelryの側で", "romaji"))

    def test_side_compounds_stay_gawa(self):
        self.assertEqual(kanjiLineToReading("右側にいて", "romaji"), "migigawa ni i te")
        self.assertEqual(kanjiLineToReading("会社側に", "romaji"), "kaisha gawa ni")


class HirakeReadingTests(unittest.TestCase):
    def test_bare_hirake_ends_a_phrase(self):
        # ITZY "RINGO": 開け On my own is ひらけ "open up the path"; UniDic says あけ.
        self.assertTrue(kanjiLineToReading("開け On my own", "romaji").startswith("hirake"))
        self.assertEqual(kanjiLineToReading("開け", "romaji"), "hirake")

    def test_conjugated_forms_stay_ake(self):
        self.assertEqual(kanjiLineToReading("開けて", "romaji"), "ake te")
        self.assertEqual(kanjiLineToReading("開けた", "romaji"), "ake ta")


class ContractionSpacingTests(unittest.TestCase):
    def test_straight_and_curly_apostrophes_keep_the_word_whole(self):
        for line in ("don't stop", "don’t stop", "It’s me"):
            self.assertEqual(kanjiLineToReading(line, "romaji"), line)
            self.assertEqual(kanjiLineToReading(line, "hiragana"), line)

    def test_joinContractions_repairs_a_split_but_leaves_dropped_g_words(self):
        from core.japanese_utils import joinContractions
        self.assertEqual(joinContractions("How’ s your day, don' t, I’ ll, You’ re"), "How’s your day, don't, I’ll, You’re")
        self.assertEqual(joinContractions("Goin’ too hard, gon' be fine"), "Goin’ too hard, gon' be fine")

    def test_mixed_lines_never_get_a_space_inside_a_contraction(self):
        for line in ("気になるのさ How’s your day", "ただ I’ll be there", "君は You’re special to me"):
            out = kanjiLineToReading(line, "romaji")
            self.assertNotRegex(out, r"[’'] ")
