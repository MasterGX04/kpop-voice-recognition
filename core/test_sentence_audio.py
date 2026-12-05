"""
Tests for core/sentence_audio.py. The network (edge-tts) is replaced by a fake, and the cache points at a tempdir. Run with:
    python -m unittest core.test_sentence_audio -v
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

from core import sentence_audio as sa


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


async def _fakeSynth(text, voice, rate, path):
    with open(path, "wb") as f:
        f.write(f"{voice}|{rate}|{text}".encode("utf-8"))


async def _failingSynth(text, voice, rate, path):
    raise ConnectionError("offline")


class _CacheCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp()
        patcher = mock.patch.object(sa, "CACHE_DIR", self._tmp)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(shutil.rmtree, self._tmp, True)


class VoiceTests(unittest.TestCase):
    def test_voice_is_stable_per_sentence_and_both_voices_get_used(self):
        sentences = [f"これはテスト{i}です。" for i in range(200)]
        self.assertEqual([sa.voiceFor(s) for s in sentences], [sa.voiceFor(s) for s in sentences])
        counts = {v: sum(sa.voiceFor(s) == v for s in sentences) for v in sa.VOICES}
        self.assertTrue(all(60 <= n <= 140 for n in counts.values()), counts)

    def test_markers_and_line_breaks_do_not_change_what_is_spoken(self):
        self.assertEqual(sa.speakable("あ || い\nう"), "あ い う")
        self.assertEqual(sa.voiceFor("あ || い"), sa.voiceFor("あ い"))


class EnsureTests(_CacheCase):
    def test_first_call_makes_the_clip_and_second_reuses_it(self):
        with mock.patch.object(sa, "_synth", _fakeSynth):
            path = sa.ensureAudio("学校に行きます。")
            self.assertTrue(os.path.exists(path))
            self.assertIn(sa.voiceFor("学校に行きます。"), _read(path))
            self.assertTrue(sa.isCached("学校に行きます。"))
        with mock.patch.object(sa, "_synth", _failingSynth):          # a cached clip needs no network
            self.assertEqual(sa.ensureAudio("学校に行きます。"), path)

    def test_slow_is_its_own_file_with_a_slower_rate(self):
        with mock.patch.object(sa, "_synth", _fakeSynth):
            normal, slow = sa.ensureAudio("先生です。"), sa.ensureAudio("先生です。", "slow")
        self.assertNotEqual(normal, slow)
        self.assertIn("-30%", _read(slow))

    def test_offline_gives_a_plain_error_and_leaves_no_partial_file(self):
        with mock.patch.object(sa, "_synth", _failingSynth):
            with self.assertRaises(sa.SpeechUnavailable):
                sa.ensureAudio("先生です。")
        self.assertFalse(sa.isCached("先生です。"))
        leftovers = [f for _, _, files in os.walk(self._tmp) for f in files]
        self.assertEqual(leftovers, [])

    def test_empty_text_and_bad_speed_are_rejected(self):
        with self.assertRaises(ValueError):
            sa.ensureAudio("  ")
        with self.assertRaises(ValueError):
            sa.ensureAudio("あ", "fast")


class PregenerateTests(_CacheCase):
    def test_makes_only_missing_clips_and_respects_limit(self):
        texts = [f"文{i}です。" for i in range(6)]
        with mock.patch.object(sa, "_synth", _fakeSynth):
            first = sa.pregenerate(texts, limit=4)
            self.assertEqual((first["made"], first["already"], first["total"]), (4, 0, 6))
            second = sa.pregenerate(texts)
        self.assertEqual((second["made"], second["already"]), (2, 4))

    def test_stops_early_when_everything_fails(self):
        with mock.patch.object(sa, "_synth", _failingSynth):
            result = sa.pregenerate([f"文{i}です。" for i in range(40)])
        self.assertTrue(result["stoppedEarly"])
        self.assertLess(result["failed"], 40)
        self.assertEqual(result["made"], 0)


if __name__ == "__main__":
    unittest.main()
