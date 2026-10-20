"""Tests for core/line_timing.py (the timing glue shared by the flashcard API and the Tk LyricBox)."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

from core import line_timing, tap_store
from core.lyric_text import READING_OPEN as RO, READING_CLOSE as RC, PAUSE_MARK as M

ROWS = [["Sana", 922, 936, False, False], ["Sana", 941, 1045, False, False]]
RAW = "恋" + RO + "こ" + M + "い" + RC + "をしてから"


class LineTimingTests(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)

    def _entries(self, korean=RAW):
        return mock.patch("core.vocab_sync._readLyricEntries", return_value=[{"lyricId": "L1", "korean": korean}])

    def test_tap_key_per_unit(self):
        self.assertEqual(line_timing.tapKey("L1", "word"), "L1")
        self.assertEqual(line_timing.tapKey("L1", "syllable"), "L1#syllable")

    def test_timing_text_recovers_raw_lyric_and_resolves_id(self):
        with self._entries("恋|をしてから"):
            text, lyricId = line_timing.timingText("TWICE", "Doughnut", "恋をしてから", None)
        self.assertEqual((text, lyricId), ("恋をしてから", "L1"))

    def test_timing_text_without_match_is_clean_line(self):
        with mock.patch("core.vocab_sync._readLyricEntries", return_value=[]):
            self.assertEqual(line_timing.timingText("TWICE", "Doughnut", "恋をしてから", "X"), ("恋をしてから", "X"))

    def test_timed_without_take_is_none_status(self):
        result = line_timing.timed("TWICE", "Doughnut", 922, 1045, "恋をしてから", "L1", ROWS, ["Sana"], "Japanese", None)
        self.assertEqual(result["tapStatus"], "none")
        self.assertEqual(result["lyricId"], "L1")
        self.assertTrue(result["words"])

    def test_timed_applies_saved_take(self):
        base = line_timing.timed("TWICE", "Doughnut", 922, 1045, "恋をしてから", "L1", ROWS, ["Sana"], "Japanese", "word")
        tap_store.saveTake("TWICE", "Doughnut", "L1", base["words"], {0: 930.0}, lag=0, rate=1.0)
        result = line_timing.timed("TWICE", "Doughnut", 922, 1045, "恋をしてから", "L1", ROWS, ["Sana"], "Japanese", None)
        self.assertEqual(result["tapStatus"], "ok")
        self.assertEqual(result["tapUnit"], "word")

    def test_timed_lyric_needs_a_span(self):
        entry = {"lyricId": "L1", "korean": "恋をしてから", "memberName": "Sana"}
        self.assertIsNone(line_timing.timedLyric("TWICE", "Doughnut", entry, ROWS, None))
        self.assertIsNone(line_timing.timedLyric("TWICE", "Doughnut", entry, ROWS, (1045, 922)))

    def test_timed_lyric_uses_entry_singer_and_span(self):
        entry = {"lyricId": "L1", "korean": "恋をしてから", "memberName": "Sana"}
        with self._entries():
            result = line_timing.timedLyric("TWICE", "Doughnut", entry, ROWS, (922, 1045))
        self.assertEqual(result["lyricId"], "L1")
        self.assertEqual(result["tapStatus"], "none")

    def test_time_song_times_every_language_but_skips_adlibs(self):
        entries = [
            {"lyricId": "L1", "korean": "恋をしてから", "language": "Japanese", "memberName": ["Sana"], "startChunk": 911},
            {"lyricId": "L2", "english": "Hey you", "language": "English", "memberName": ["Sana"], "startChunk": 911},
            {"lyricId": "L3", "korean": "ah", "language": "Japanese", "memberName": ["Sana"], "startChunk": 911, "isAdLib": True},
        ]
        with mock.patch("core.vocab_sync._readLyricEntries", return_value=entries):
            out = line_timing.timeSong("TWICE", "Doughnut", entries, labels=ROWS)
        self.assertEqual(list(out), ["L1", "L2"])
        self.assertEqual([w for _, w in line_timing.wordStarts(out["L2"]["timing"])], ["Hey", "you"])
        self.assertEqual(out["L1"]["span"][1], 1045)

    def test_lit_words_is_a_pure_function_of_the_chunk(self):
        timing = line_timing.timed("TWICE", "Doughnut", 922, 1045, "恋をしてから", "L1", ROWS, ["Sana"], "Japanese", "word")
        starts = [c for c, _ in line_timing.wordStarts(timing)]
        self.assertEqual(line_timing.litWords(timing, starts[0] - 1), [])
        self.assertEqual(line_timing.litWords(timing, starts[-1]), list(range(len(starts))))
        forward = line_timing.litWords(timing, starts[1])
        line_timing.litWords(timing, starts[-1])
        self.assertEqual(line_timing.litWords(timing, starts[1]), forward)   # seeking back gives the same set

    def test_identical_line_by_another_member_borrows_the_take_shifted(self):
        rows = [["Sana", 100, 160, False, False], ["Mina", 300, 360, False, False]]
        entries = [
            {"lyricId": "A", "english": "I miss you", "language": "English", "memberName": ["Sana"], "startChunk": 89},
            {"lyricId": "B", "english": "I miss you", "language": "English", "memberName": ["Mina"], "startChunk": 289},
        ]
        with mock.patch("core.vocab_sync._readLyricEntries", return_value=entries):
            out = line_timing.timeSong("G", "S", entries, labels=rows)
            a = out["A"]["timing"]
            self.assertEqual(a["tapStatus"], "none")
            tap_store.saveTake("G", "S", "A", a["words"], {1: 130.0, 2: 150.0}, lag=0, rate=1.0)
            out = line_timing.timeSong("G", "S", entries, labels=rows)
        starts = lambda t: [c for c, _ in line_timing.wordStarts(t)]
        self.assertEqual(out["B"]["timing"]["tapBorrowedFrom"], "A")
        self.assertEqual(out["B"]["timing"]["tapStatus"], "ok")
        self.assertEqual(starts(out["B"]["timing"]), [c + 200 for c in starts(out["A"]["timing"])])

    def test_different_text_does_not_borrow(self):
        rows = [["Sana", 100, 160, False, False], ["Mina", 300, 360, False, False]]
        entries = [
            {"lyricId": "A", "english": "I miss you", "language": "English", "memberName": ["Sana"], "startChunk": 89},
            {"lyricId": "B", "english": "I miss me", "language": "English", "memberName": ["Mina"], "startChunk": 289},
        ]
        with mock.patch("core.vocab_sync._readLyricEntries", return_value=entries):
            words = line_timing.timeSong("G", "S", entries, labels=rows)["A"]["timing"]["words"]
            tap_store.saveTake("G", "S", "A", words, {1: 130.0}, lag=0, rate=1.0)
            out = line_timing.timeSong("G", "S", entries, labels=rows)
        self.assertEqual(out["B"]["timing"]["tapStatus"], "none")

    def test_case_and_punctuation_do_not_block_borrowing(self):
        rows = [["Sana", 100, 160, False, False], ["Mina", 300, 360, False, False]]
        entries = [
            {"lyricId": "A", "english": "I miss you", "language": "English", "memberName": ["Sana"], "startChunk": 89},
            {"lyricId": "B", "english": "i Miss, you!", "language": "English", "memberName": ["Mina"], "startChunk": 289},
        ]
        with mock.patch("core.vocab_sync._readLyricEntries", return_value=entries):
            words = line_timing.timeSong("G", "S", entries, labels=rows)["A"]["timing"]["words"]
            tap_store.saveTake("G", "S", "A", words, {1: 130.0}, lag=0, rate=1.0)
            out = line_timing.timeSong("G", "S", entries, labels=rows)
        self.assertEqual(out["B"]["timing"]["tapBorrowedFrom"], "A")
        self.assertEqual(out["B"]["timing"]["pieces"][0]["text"], "i")   # still shows its own text

    @staticmethod
    def _piece(text, labels, starts, isWord=True):
        return {"text": text, "isWord": isWord, "startChunk": starts[0] if starts else None,
                "syllables": [{"label": l, "startChunk": c} for l, c in zip(labels, starts)]}

    def test_kana_word_lights_syllable_by_syllable(self):
        timing = {"pieces": [self._piece("してから", ["し", "て", "か", "ら"], [10, 12, 15, 18]),
                             {"text": " ", "isWord": False}]}
        segments, starts = line_timing.karaokeUnits(timing)
        self.assertEqual(segments, [(0, 1, 0), (1, 2, 1), (2, 3, 2), (3, 4, 3), (4, 5, None)])
        self.assertEqual(starts, [10, 12, 15, 18])
        self.assertEqual(line_timing.litUnits(timing, 15), [0, 1, 2])

    def test_long_vowel_label_and_katakana_fold(self):
        timing = {"pieces": [self._piece("そう", ["そ", "ー"], [5, 9]), self._piece("ステージ", ["ス", "テ", "ー", "ジ"], [20, 22, 24, 26])]}
        segments, starts = line_timing.karaokeUnits(timing)
        self.assertEqual(starts, [5, 9, 20, 22, 24, 26])
        self.assertEqual(len(segments), 6)

    def test_kanji_then_okurigana_split_per_run(self):
        timing = {"pieces": [self._piece("浮かび上がる", ["う", "か", "び", "あ", "が", "る"], [1, 2, 3, 4, 6, 7])]}
        segments, starts = line_timing.karaokeUnits(timing)
        self.assertEqual(segments, [(0, 1, 0), (1, 2, 1), (2, 3, 2), (3, 4, 3), (4, 5, 4), (5, 6, 5)])
        self.assertEqual(starts, [1, 2, 3, 4, 6, 7])

    def test_kanji_run_covers_several_syllables_and_particle_readings(self):
        timing = {"pieces": [self._piece("瞬間に", ["しゅ", "ん", "か", "ん", "に"], [1, 2, 3, 4, 5]),
                             self._piece("君は", ["き", "み", "わ"], [8, 9, 10])]}
        segments, starts = line_timing.karaokeUnits(timing)
        self.assertEqual(segments, [(0, 2, 0), (2, 3, 1), (3, 4, 2), (4, 5, 3)])   # 瞬間 | に ; 君 | は (sung わ)
        self.assertEqual(starts, [1, 5, 8, 10])

    def test_kanji_only_latin_and_mismatched_words_stay_whole(self):
        timing = {"pieces": [self._piece("心", ["こ", "こ", "ろ"], [1, 2, 3]),
                             self._piece("Mind", ["Mind"], [4]),
                             self._piece("ときま", ["と", "き", "わ"], [6, 7, 8])]}
        segments, starts = line_timing.karaokeUnits(timing)
        self.assertEqual(segments, [(0, 1, 0), (1, 5, 1), (5, 8, 2)])
        self.assertEqual(starts, [1, 4, 6])

    def test_long_multi_character_unit_steps_through_its_characters(self):
        piece = {"text": "now,", "isWord": True, "startChunk": 100, "endChunk": 130}
        segments, starts = line_timing.karaokeUnits({"pieces": [piece]})
        self.assertEqual(segments, [(0, 1, 0), (1, 2, 1), (2, 4, 2)])     # n | o | w,  (comma stays with w)
        self.assertEqual(starts, [100, 110, 120])

    def test_short_unit_and_single_character_stay_whole(self):
        quick = {"text": "now", "isWord": True, "startChunk": 100, "endChunk": 105}
        held = {"text": "あ", "isWord": True, "startChunk": 200, "endChunk": 260}
        segments, starts = line_timing.karaokeUnits({"pieces": [quick, held]})
        self.assertEqual(segments, [(0, 3, 0), (3, 4, 1)])
        self.assertEqual(starts, [100, 200])

    def test_hangul_word_lights_each_block_at_its_tapped_time(self):
        """Fake Love: syllable taps on a Korean word must not be replaced by an even step across the word."""
        syllables = [{"label": ch, "startChunk": s, "endChunk": s + 20} for ch, s in zip("위해서", (100, 105, 160))]
        piece = {"text": "위해서,", "isWord": True, "startChunk": 100, "endChunk": 180, "syllables": syllables}
        segments, starts = line_timing.karaokeUnits({"pieces": [piece]})
        self.assertEqual(segments, [(0, 1, 0), (1, 2, 1), (2, 4, 2)])     # comma stays with 서
        self.assertEqual(starts, [100, 105, 160])


if __name__ == "__main__":
    unittest.main()
