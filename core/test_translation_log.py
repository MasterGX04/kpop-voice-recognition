"""
Tests for core/translation_log.py (the translation quiz's attempt log). Each test runs in a throwaway
working directory so it gets its own data/vocab_srs.db. Run with:
    python -m unittest core.test_translation_log -v
"""

import os
import shutil
import tempfile
import unittest

from core import translation_log as log

_LINE = "元の形に戻れない Level"


def _result(score, **extra):
    return {"score": score, "reference_translation": "can't go back", "feedback": "ok",
            "missed": ["x"], "got_right": ["y"], **extra}


class _Base(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)


class AttemptLogTests(_Base):
    def test_a_line_never_tried_has_no_history_and_an_empty_summary(self):
        self.assertEqual(log.getLineHistory("Japanese", "G", "S", _LINE), [])
        self.assertEqual(log.getLineSummary("Japanese", "G", "S", _LINE),
                         {"attempts": 0, "first": None, "last": None, "best": None})

    def test_attempts_are_saved_with_everything_and_come_back_oldest_first(self):
        log.recordAttempt("Japanese", "G", "S", "L1", _LINE, "can't return", _result(5.5), model="m", nowTs=100)
        log.recordAttempt("Japanese", "G", "S", "L1", _LINE, "can't go back to the form", _result(8.0), nowTs=200)
        history = log.getLineHistory("Japanese", "G", "S", _LINE)
        self.assertEqual([a["score"] for a in history], [5.5, 8.0])
        self.assertEqual(history[0]["answer"], "can't return")
        self.assertEqual(history[0]["missed"], ["x"])
        self.assertEqual(history[0]["gotRight"], ["y"])
        self.assertEqual(history[0]["model"], "m")
        self.assertEqual(history[1]["attemptedTs"], 200)

    def test_summary_shows_first_last_and_best_so_improvement_is_visible(self):
        for ts, score in ((1, 4.0), (2, 9.0), (3, 7.0)):
            log.recordAttempt("Korean", "G", "S", None, _LINE, "a", _result(score), nowTs=ts)
        self.assertEqual(log.getLineSummary("Korean", "G", "S", _LINE),
                         {"attempts": 3, "first": 4.0, "last": 7.0, "best": 9.0})

    def test_a_line_is_identified_by_language_group_song_and_exact_text(self):
        log.recordAttempt("Japanese", "G", "S", None, _LINE, "a", _result(6.0), nowTs=1)
        self.assertEqual(len(log.getLineHistory("Japanese", "G", "S", _LINE)), 1)
        self.assertEqual(log.getLineHistory("Japanese", "G", "Other song", _LINE), [])
        self.assertEqual(log.getLineHistory("Japanese", "Other group", "S", _LINE), [])
        self.assertEqual(log.getLineHistory("Korean", "G", "S", _LINE), [])
        self.assertEqual(log.getLineHistory("Japanese", "G", "S", _LINE + "!"), [])

    def test_scores_keep_their_decimal(self):
        log.recordAttempt("Japanese", "G", "S", None, _LINE, "a", _result(7.8), nowTs=1)
        self.assertEqual(log.getLineHistory("Japanese", "G", "S", _LINE)[0]["score"], 7.8)

    def test_attempts_survive_reopening_the_database(self):
        log.recordAttempt("Japanese", "G", "S", None, _LINE, "a", _result(6.0), nowTs=1)
        from core import vocab_db
        vocab_db._initializedDbPaths.clear()          # a fresh process: schema script runs again, data must remain
        self.assertEqual(len(log.getLineHistory("Japanese", "G", "S", _LINE)), 1)


class ProgressTests(_Base):
    def test_progress_compares_first_and_latest_over_retried_lines_only(self):
        # line A: 4 -> 8 (retried); line B: 6 (tried once - must not drag the first/last averages)
        log.recordAttempt("Japanese", "G", "S", None, "A", "a", _result(4.0), nowTs=1)
        log.recordAttempt("Japanese", "G", "S", None, "A", "a", _result(8.0), nowTs=2)
        log.recordAttempt("Japanese", "G", "S", None, "B", "b", _result(6.0), nowTs=3)
        progress = log.getProgress()
        self.assertEqual((progress["linesTried"], progress["attempts"], progress["retriedLines"]), (2, 3, 1))
        self.assertEqual((progress["avgFirst"], progress["avgLast"]), (4.0, 8.0))
        self.assertEqual(progress["avgBest"], 7.0)                      # best of A (8) and B (6)

    def test_lines_are_listed_most_recently_tried_first_with_their_scores(self):
        log.recordAttempt("Japanese", "G", "S", None, "A", "a", _result(4.0), nowTs=1)
        log.recordAttempt("Japanese", "G", "S", None, "B", "b", _result(6.0), nowTs=2)
        log.recordAttempt("Japanese", "G", "S", None, "A", "a", _result(8.0), nowTs=3)
        lines = log.getProgress()["lines"]
        self.assertEqual([l["lineText"] for l in lines], ["A", "B"])
        self.assertEqual((lines[0]["attempts"], lines[0]["first"], lines[0]["last"], lines[0]["best"]), (2, 4.0, 8.0, 8.0))

    def test_progress_can_be_limited_to_one_language_and_is_empty_when_nothing_tried(self):
        self.assertEqual(log.getProgress()["linesTried"], 0)
        self.assertIsNone(log.getProgress()["avgFirst"])
        log.recordAttempt("Japanese", "G", "S", None, "A", "a", _result(4.0), nowTs=1)
        log.recordAttempt("Korean", "G", "S", None, "B", "b", _result(6.0), nowTs=2)
        self.assertEqual(log.getProgress("Korean")["linesTried"], 1)
        self.assertEqual(log.getProgress("Japanese")["lines"][0]["lineText"], "A")


if __name__ == "__main__":
    unittest.main()
