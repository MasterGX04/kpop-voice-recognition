"""
Tests for core/lyric_grader.py. The pure counting / scoring functions are tested with hand-made numbers; one
integration test runs the real tokenizer on a short lyric. Run with:
    python -m unittest core.test_lyric_grader -v
"""

import unittest

from core import lyric_grader as g


def _stats(**kw):
    base = {"lines": 40, "jpChars": 400, "latinLetters": 100, "englishShare": 0.2, "jpLines": 30, "jpLineShare": 0.75,
            "uniqueJpLines": 30, "freshJpLines": 30, "repeatShare": 0.0, "mostRepeatedCount": 1, "mostRepeatedLine": "", "noJapaneseLines": 5, "koreanShare": 0.0, "katakanaWords": 0}
    base.update(kw)
    return base


def _words(easy=0, cognate=0, mid=0, hard=0, rare=0, tokens=None):
    unique = easy + cognate + mid + hard + rare
    return {"tokens": tokens if tokens is not None else unique * 2, "unique": unique,
            "counts": {"easy": easy, "cognate": cognate, "mid": mid, "hard": hard, "rare": rare},
            "buckets": {}}


class CleanAndStatsTests(unittest.TestCase):
    def test_clean_drops_labels_and_blank_lines(self):
        lines = g.cleanLyrics("[Jimin/Jungkook] 離れていても\n\n  [Verse 1]  \n君と音で繋がる woah\n【サビ】夢")
        self.assertEqual(lines, ["離れていても", "君と音で繋がる woah", "夢"])

    def test_english_share_and_line_counts(self):
        stats = g.textStats(["君の声", "We can't stop", "君の声", "夢の中"], morae=12)
        self.assertEqual(stats["jpLines"], 3)
        self.assertEqual(stats["uniqueJpLines"], 2)
        self.assertEqual(stats["noJapaneseLines"], 1)
        self.assertEqual(stats["englishSyllables"], 3)                  # we / can't / stop
        self.assertAlmostEqual(stats["englishShare"], 3 / (3 + 12))     # sung length, not letters

    def test_korean_is_a_third_language_counted_by_hangul_syllables(self):
        stats = g.textStats(["너와 나", "I love you", "君の声"], morae=5)
        self.assertEqual(stats["koreanSyllables"], 3)                    # 너 / 와 / 나
        self.assertEqual(stats["englishSyllables"], 3)                   # I / love / you
        self.assertAlmostEqual(stats["koreanShare"], 3 / 11)
        self.assertAlmostEqual(stats["englishShare"], 3 / 11)
        self.assertEqual(stats["noJapaneseLines"], 2)                    # the Korean line and the English line

    def test_all_japanese_has_zero_english_share(self):
        self.assertEqual(g.textStats(["君の声"], morae=5)["englishShare"], 0.0)

    def test_katakana_runs_counted_once_each(self):
        self.assertEqual(g.textStats(["スーパー スーパー コーヒー"], morae=12)["katakanaWords"], 2)

    def test_english_syllable_counts(self):
        for text, expected in [("hot mess", 2), ("love", 1), ("beautiful", 3), ("listen", 2), ("little", 2), ("I", 1),
                               ("We can't stop", 3), ("", 0), ("君の声", 0)]:
            self.assertEqual(g.countEnglishSyllables(text), expected, text)

    def test_morae_count_fused_small_kana_as_one_beat(self):
        for kana, expected in [("キョウ", 2), ("ガッコウ", 4), ("シャ", 1), ("ファ", 1), ("コーヒー", 4), ("ん", 1), ("", 0)]:
            self.assertEqual(g.countMorae(kana), expected, kana)

    def test_japanese_morae_uses_the_kanji_readings(self):
        self.assertEqual(g.japaneseMorae("学校"), 4)                     # がっこう
        self.assertEqual(g.japaneseMorae("I love you"), 0)               # English adds no Japanese beats
        self.assertEqual(g.japaneseMorae("君の声"), 5)                   # きみ + の + こえ

    def test_letters_would_have_inflated_the_share(self):
        # The reason the share is by sung length: 3 English words vs a short Japanese line is about even in length,
        # but by raw characters English would look far bigger.
        lines = ["Hot mess baby", "君の声が聞こえる"]
        stats = g.textStats(lines, morae=g.japaneseMorae("君の声が聞こえる"))
        letters = sum(ch.isascii() and ch.isalpha() for ch in "".join(lines))
        self.assertGreater(letters / (letters + stats["jpChars"]), stats["englishShare"])


class RepeatedLyricsTests(unittest.TestCase):
    def test_a_chorus_repeated_word_for_word(self):
        chorus = "君の声が聞こえる"
        n = g.lineNovelty([chorus, "僕の心に差し込む", chorus, chorus])
        self.assertEqual((n["freshJpLines"], n["exactRepeats"], n["nearRepeats"]), (2, 2, 0))
        self.assertAlmostEqual(n["repeatShare"], 0.5)
        self.assertEqual((n["mostRepeatedCount"], n["mostRepeatedLine"]), (3, chorus))

    def test_only_the_japanese_part_is_compared(self):
        n = g.lineNovelty(["暗闇の中で your light woah", "暗闇の中で my light woah"])
        self.assertEqual((n["freshJpLines"], n["exactRepeats"]), (1, 1))

    def test_a_lightly_tweaked_chorus_counts_as_a_near_repeat(self):
        n = g.lineNovelty(["目を閉じてみればきっと", "目を閉じてみればずっと"])
        self.assertEqual((n["freshJpLines"], n["exactRepeats"], n["nearRepeats"]), (1, 0, 1))

    def test_a_chorus_that_really_changes_is_new_material(self):
        n = g.lineNovelty(["夢の中で君と踊りたい", "星が降る夜に君を探す"])
        self.assertEqual((n["freshJpLines"], n["nearRepeats"], n["repeatShare"]), (2, 0, 0.0))

    def test_short_lines_must_match_exactly(self):
        self.assertEqual(g.lineNovelty(["夢中", "無中"])["freshJpLines"], 2)
        self.assertEqual(g.lineNovelty(["夢中", "夢中"])["exactRepeats"], 1)

    def test_no_japanese_lines_is_harmless(self):
        self.assertEqual(g.lineNovelty([])["repeatShare"], 0.0)

    def test_a_repeated_chorus_makes_a_song_worth_less(self):
        words = _words(easy=40, tokens=80)
        changing = g.scoreSong(_stats(freshJpLines=40, repeatShare=0.05), words)["worth"]
        repeated = g.scoreSong(_stats(freshJpLines=40, repeatShare=0.55), words)["worth"]
        self.assertGreater(changing, repeated)

    def test_repeats_only_ever_subtract_never_add(self):
        # A short song with no repeats must not score better than the same song with a chorus repeated.
        words = _words(easy=40, tokens=80)
        none = g.scoreSong(_stats(repeatShare=0.0), words)["worth"]
        some = g.scoreSong(_stats(repeatShare=0.3), words)["worth"]
        self.assertAlmostEqual(none - some, 2.0 * 0.3)
        self.assertGreaterEqual(g.scoreSong(_stats(repeatShare=1.0), _words(hard=2, tokens=4))["worth"], 0.0)

    def test_repeats_still_make_the_words_easier_to_absorb(self):
        # EASE uses word repetition: the same vocabulary heard more often is easier. Only WORTH penalises padding.
        self.assertGreater(g.scoreSong(_stats(), _words(easy=30, tokens=120))["ease"],
                           g.scoreSong(_stats(), _words(easy=30, tokens=40))["ease"])

    def test_repeated_chorus_gets_a_note(self):
        text = " ".join(g.notes(_stats(repeatShare=0.44, mostRepeatedCount=6), _words(easy=40, tokens=80)))
        self.assertIn("repeats", text)
        self.assertIn("6x", text)
        self.assertNotIn("repeats", " ".join(g.notes(_stats(repeatShare=0.1), _words(easy=40, tokens=80))))


class ClassifyAndScoreTests(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        patcher = mock.patch("core.known_vocab.loadKnownVocab", return_value={"status": {}, "kanji": set()})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_graduated_flashcard_word_is_known_and_its_kanji_ease_harder_words(self):
        from unittest import mock
        from core import word_difficulty
        known = {"status": {"愛": "known"}, "kanji": {"愛", "苛"}}
        self.assertEqual(word_difficulty.classify("愛", None, False, known)["bucket"], "known")
        self.assertEqual(word_difficulty.classify("苛立つ", "いらだつ", False, known)["bucket"], "mid")   # 立 is N5-N3
        self.assertEqual(word_difficulty.classify("苛立つ", "いらだつ", False, None)["bucket"], "rare")

    def test_known_words_get_half_credit_toward_useful(self):
        words = _words(easy=10)
        words["counts"].update(known=10, learning=0)
        words["unique"] = 20
        self.assertEqual(g.scoreSong(_stats(), words)["useful"], 15)

    def test_only_a_confirmed_cognate_counts_as_cheap(self):
        confirmed = {"lemma": "zzz-a", "lemmaReading": "", "chineseCognate": {"status": "confirmed"}}
        japanCoined = {"lemma": "zzz-b", "lemmaReading": "", "chineseCognate": {"status": "not_attested"}}
        nativeWord = {"lemma": "zzz-c", "lemmaReading": "", "chineseCognate": None}
        counts = g.wordStats([confirmed, japanCoined, nativeWord])["counts"]
        self.assertEqual((counts["cognate"], counts["rare"]), (1, 2))           # made-up words are in no list: rare

    def test_a_confirmed_cognate_beats_its_n1_tag_in_the_word_ease(self):
        from core import jlpt_levels
        self.assertEqual(jlpt_levels.getVocabLevel("情熱", "じょうねつ"), "N1")      # the premise: it IS tagged N1
        entries = [{"lemma": "情熱", "lemmaReading": "じょうねつ", "chineseCognate": {"status": "confirmed"}}]
        self.assertEqual(g.wordStats(entries)["counts"], {"known": 0, "learning": 0, "easy": 0, "cognate": 1, "mid": 0, "hard": 0, "rare": 0})

    def test_a_basic_word_missing_from_the_jlpt_list_is_easy_not_unlisted(self):
        # 顔 is in no JLPT vocabulary list, but it is the most basic of words.
        entries = [{"lemma": "顔", "lemmaReading": "かお", "chineseCognate": None}]
        self.assertEqual(g.wordStats(entries)["counts"]["easy"], 1)

    def test_easier_vocab_scores_higher(self):
        easy = g.scoreSong(_stats(), _words(easy=50, tokens=100))
        hard = g.scoreSong(_stats(), _words(hard=40, rare=10, tokens=100))
        self.assertGreater(easy["ease"], hard["ease"])
        self.assertGreater(easy["worth"], hard["worth"])

    def test_mostly_english_is_less_worth_it(self):
        words = _words(easy=40, tokens=80)
        self.assertGreater(g.scoreSong(_stats(englishShare=0.1), words)["worth"],
                           g.scoreSong(_stats(englishShare=0.8), words)["worth"])

    def test_more_distinct_japanese_lines_is_more_worth_it(self):
        words = _words(easy=40, tokens=80)
        self.assertGreater(g.scoreSong(_stats(freshJpLines=40), words)["worth"],
                           g.scoreSong(_stats(freshJpLines=5), words)["worth"])

    def test_english_never_makes_a_song_easier(self):
        # Same vocabulary, very different amounts of English: EASE must not move (it rates only the Japanese).
        words = _words(easy=30, rare=10, tokens=80)
        low = g.scoreSong(_stats(englishShare=0.1), words)["ease"]
        high = g.scoreSong(_stats(englishShare=0.7), words)["ease"]
        self.assertAlmostEqual(low, high)

    def test_hot_mess_style_song_is_flagged_as_not_japanese(self):
        score = g.scoreSong(_stats(englishShare=0.76, jpLineShare=0.26, freshJpLines=16), _words(easy=15, rare=10, tokens=36))
        self.assertTrue(score["notJapanese"])
        self.assertTrue(score["verdict"].startswith("NOT REALLY A JAPANESE SONG"))

    def test_english_plus_korean_can_trigger_the_flag_when_neither_does_alone(self):
        # NewJeans' Supernatural: each language alone is under 60% but together they bury the Japanese.
        stats = _stats(englishShare=0.35, koreanShare=0.30, jpLineShare=0.5)
        self.assertTrue(g.isMostlyNotJapanese(stats))
        self.assertFalse(g.isMostlyNotJapanese(_stats(englishShare=0.35, koreanShare=0.0, jpLineShare=0.5)))

    def test_korean_lowers_the_japanese_share_in_worth(self):
        words = _words(easy=40, tokens=80)
        self.assertGreater(g.scoreSong(_stats(englishShare=0.1, koreanShare=0.0), words)["worth"],
                           g.scoreSong(_stats(englishShare=0.1, koreanShare=0.4), words)["worth"])

    def test_verdict_only_mentions_korean_when_the_song_has_korean(self):
        english = g.scoreSong(_stats(englishShare=0.76, jpLineShare=0.26, koreanShare=0.0), _words(easy=15, tokens=30))
        mixed = g.scoreSong(_stats(englishShare=0.35, jpLineShare=0.2, koreanShare=0.30), _words(easy=15, tokens=30))
        self.assertNotIn("Korean", english["verdict"])
        self.assertIn("mostly English with", english["verdict"])
        self.assertIn("English / Korean", mixed["verdict"])

    def test_the_report_leaves_korean_out_of_an_english_and_japanese_song(self):
        report = g.buildReport("君の声は聞こえてる\n僕の心に差し込む\nYou're my light")
        self.assertNotIn("Korean", report)
        self.assertIn("English", report)

    def test_the_report_shows_korean_when_the_song_has_it(self):
        report = g.buildReport("君の声は聞こえてる\n너와 나\n僕の心に差し込む")
        self.assertIn("Korean", report)

    def test_korean_gets_its_own_note(self):
        self.assertIn("Korean", " ".join(g.notes(_stats(koreanShare=0.3), _words(easy=40, tokens=80))))

    def test_few_japanese_lines_alone_trigger_the_flag(self):
        self.assertTrue(g.isMostlyNotJapanese(_stats(englishShare=0.4, jpLineShare=0.2)))

    def test_an_english_heavy_but_real_japanese_song_is_not_flagged(self):
        # Measured by sung length: Crush (IVE) is 38% English, TWICE's Funny Valentine (the most English song in the
        # library) is 48%; both have over half their lines in Japanese.
        self.assertFalse(g.isMostlyNotJapanese(_stats(englishShare=0.38, jpLineShare=0.54)))
        self.assertFalse(g.isMostlyNotJapanese(_stats(englishShare=0.48, jpLineShare=0.52)))

    def test_scores_stay_between_0_and_10(self):
        for words in (_words(easy=300, tokens=900), _words(hard=1, tokens=1), _words()):
            s = g.scoreSong(_stats(), words)
            self.assertTrue(0 <= s["ease"] <= 10 and 0 <= s["worth"] <= 10, s)

    def test_verdict_thresholds(self):
        self.assertTrue(g._verdictFor(8.0).startswith("YES"))
        self.assertTrue(g._verdictFor(6.0).startswith("MAYBE"))
        self.assertTrue(g._verdictFor(3.0).startswith("PROBABLY SKIP"))

    def test_notes_flag_thin_english_and_hard_songs(self):
        text = " ".join(g.notes(_stats(englishShare=0.45, freshJpLines=5), _words(hard=10, rare=10, easy=5)))
        for expected in ("A lot of English", "new Japanese lines", "hard (N1", "rare (in no frequency list)"):
            self.assertIn(expected, text)


class ReportTests(unittest.TestCase):
    def test_report_on_a_short_real_lyric(self):
        report = g.buildReport("君の声は聞こえてる\n僕の心に差し込む\nYou're my light")
        self.assertIn("EASE", report)
        self.assertIn("Verdict", report)

    def test_report_without_japanese_says_so(self):
        self.assertIn("No Japanese", g.buildReport("Just English words here"))


if __name__ == "__main__":
    unittest.main()
