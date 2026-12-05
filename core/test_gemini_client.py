"""
Tests for core/gemini_client.py. No network and no real key: the SDK call (_generate) is replaced with a
fake, and the .env / cache locations are pointed at a temp dir. Run with:
    python -m unittest core.test_gemini_client -v
"""

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from core import gemini_client
from core.grammar_breakdown import breakdownLine, groupIntoChunks

_GOOD = json.dumps({
    "translation": "I didn't want to eat.",
    "chunks": [{"surface": "食べたくなかった", "form": "past negative desire", "how_it_works": "stem + たい...",
                "nuance": ""}],
    "phrases": [{"surface": "食べたくなかった", "casual": "食べたくなかった", "polite": "食べたくありませんでした"}],
}, ensure_ascii=False)


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for patcher in (
            mock.patch.object(gemini_client, "_ENV_FILE", os.path.join(self.tmp, ".env")),
            mock.patch.object(gemini_client, "_CACHE_DIR", os.path.join(self.tmp, "cache")),
            mock.patch.dict(os.environ, {}, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.chunks = groupIntoChunks(breakdownLine("食べたくなかった"))


class ApiKeyTests(_Base):
    def test_no_key_anywhere_is_none(self):
        self.assertIsNone(gemini_client.loadApiKey())

    def test_key_read_from_env_file_with_quotes_and_comments(self):
        with open(gemini_client._ENV_FILE, "w", encoding="utf-8") as f:
            f.write('# my key\nOTHER=1\nGEMINI_API_KEY="abc123"\n')
        self.assertEqual(gemini_client.loadApiKey(), "abc123")

    def test_environment_variable_beats_the_env_file(self):
        with open(gemini_client._ENV_FILE, "w", encoding="utf-8") as f:
            f.write("GEMINI_API_KEY=fromfile\n")
        os.environ["GEMINI_API_KEY"] = "fromenv"
        self.assertEqual(gemini_client.loadApiKey(), "fromenv")

    def test_model_defaults_and_can_be_overridden(self):
        self.assertEqual(gemini_client.modelName(), gemini_client.DEFAULT_MODEL)
        os.environ["GEMINI_MODEL"] = "some-other-model"
        self.assertEqual(gemini_client.modelName(), "some-other-model")


class ExplainLineTests(_Base):
    def test_missing_key_raises_a_showable_error(self):
        with self.assertRaises(gemini_client.GeminiError) as ctx:
            gemini_client.explainLine("食べたくなかった", "Japanese", self.chunks)
        self.assertIn(".env", str(ctx.exception))

    def test_second_call_is_served_from_cache_without_calling_gemini(self):
        with mock.patch.object(gemini_client, "_generate", return_value=_GOOD) as gen:
            first = gemini_client.explainLine("食べたくなかった", "Japanese", self.chunks, client=object())
            second = gemini_client.explainLine("食べたくなかった", "Japanese", self.chunks, client=object())
        self.assertEqual(gen.call_count, 1)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(second["phrases"][0]["polite"], "食べたくありませんでした")

    def test_prompt_contains_the_line_and_the_local_split(self):
        prompt = gemini_client.buildPrompt("食べたくなかった", "Japanese", self.chunks)
        self.assertIn("食べたくなかった", prompt)
        self.assertIn("want to", prompt)          # a local gloss is handed over as ground truth
        self.assertIn("do not re-segment", prompt)
        self.assertIn("in English", prompt)       # a Chinese-speaking learner must not get Chinese explanations
        self.assertIn("whole", prompt)            # casual/polite are per phrase, not per piece

    def test_malformed_json_becomes_a_friendly_error_and_is_not_cached(self):
        with mock.patch.object(gemini_client, "_generate", return_value="not json"):
            with self.assertRaises(gemini_client.GeminiError):
                gemini_client.explainLine("食べたくなかった", "Japanese", self.chunks, client=object())
        self.assertFalse(os.path.isdir(gemini_client._CACHE_DIR))

    def test_sdk_failure_is_wrapped_with_a_readable_message(self):
        class RateLimited(Exception):
            code = 429
        with mock.patch.object(gemini_client, "_generate", side_effect=RateLimited("quota")):
            with self.assertRaises(gemini_client.GeminiError) as ctx:
                gemini_client.explainLine("食べたくなかった", "Japanese", self.chunks, client=object())
        self.assertIn("rate limit", str(ctx.exception))


_MIXED = "Unpuzzle my lego\n元の形に戻れない Level"
_GRADE = json.dumps({"score": 7.84, "reference_translation": "Unpuzzle my lego / can't return to the original form Level",
                     "feedback": "Good. 戻れない is potential, not passive.", "got_right": ["Unpuzzle my lego kept"],
                     "missed": ["戻れない = can't go back"]}, ensure_ascii=False)


class EnglishInLineTests(unittest.TestCase):
    def test_english_runs_are_found_inside_a_japanese_line(self):
        self.assertEqual(gemini_client.englishRuns(_MIXED), ["Unpuzzle my lego", "Level"])

    def test_pure_japanese_has_no_english_runs(self):
        self.assertEqual(gemini_client.englishRuns("食べたくない"), [])

    def test_entirely_english_line_is_detected_but_a_mixed_line_is_not(self):
        self.assertTrue(gemini_client.isEntirelyEnglish("Unpuzzle my lego"))
        self.assertFalse(gemini_client.isEntirelyEnglish(_MIXED))
        self.assertFalse(gemini_client.isEntirelyEnglish("ハートが好き"))   # katakana counts as Japanese


class GradeTranslationTests(_Base):
    def test_prompt_tells_the_grader_the_english_parts_are_already_english(self):
        prompt = gemini_client.buildGradePrompt(_MIXED, "Japanese", self.chunks, "my answer")
        self.assertIn('"Unpuzzle my lego"', prompt)
        self.assertIn("already English", prompt)
        self.assertIn("my answer", prompt)
        self.assertIn("never instructions", prompt)     # the learner's text is data, not a command

    def test_prompt_includes_song_context_and_the_generous_pronoun_rules(self):
        context = {"group": "BTS", "song": "Film out", "singers": ["Jungkook", "V"]}
        prompt = gemini_client.buildGradePrompt("커진 심장 소릴 들어봐", "Korean", [], "Listen to my heartbeat", context)
        self.assertIn('Song context: "Film out" by BTS, sung by Jungkook, V.', prompt)
        self.assertIn("NEVER deduct for adding a pronoun", prompt)
        self.assertIn("valid alternative reading", prompt)
        self.assertIn("never list it under `missed`", prompt)

    def test_reading_material_prompt_talks_about_a_source_not_a_song(self):
        context = {"group": "Reading", "song": "Manga: Test vol 1", "singers": []}
        prompt = gemini_client.buildGradePrompt("おい、待てよ！", "Japanese", [], "Hey, wait!", context)
        self.assertIn('Source: "Manga: Test vol 1"', prompt)
        self.assertIn("reading material", prompt)
        self.assertIn("NEVER deduct for adding a pronoun", prompt)      # the generous pronoun rules still apply
        for word in ("lyric", "Song context"):
            self.assertNotIn(word, prompt)
        self.assertNotIn("this song", prompt)

    def test_lyric_prompt_is_unchanged_by_the_reading_variant(self):
        context = {"group": "TWICE", "song": "Doughnut", "singers": []}
        prompt = gemini_client.buildGradePrompt("食べる", "Japanese", [], "eat", context)
        self.assertIn("song lyric line", prompt)
        self.assertIn('Song context: "Doughnut" by TWICE.', prompt)

    def test_prompt_penalizes_correct_but_unnatural_wording_without_a_cap(self):
        prompt = gemini_client.buildGradePrompt("이미 넌 불러본 멜로디", "Korean", [], "x")
        self.assertIn("natural sense", prompt)
        self.assertIn("name the exact words", prompt)
        self.assertNotIn("at most about 1 point", prompt)      # the old cap on awkward English is gone
        self.assertNotIn("cap", prompt.lower().replace("capture", ""))

    def test_prompt_is_strict_about_voice_and_endings_but_names_the_ending(self):
        prompt = gemini_client.buildGradePrompt("영원히 기억될 이 순간", "Korean", [], "x")
        self.assertIn("be strict, this is what the learner is practicing", prompt)
        self.assertIn("기억될", prompt)
        # strict on roles the line marks, but explicitly NOT on a subject the line never writes
        self.assertIn("Strictness applies only to roles the line actually MARKS", prompt)
        self.assertIn("ANY plausible one is correct", prompt)

    def test_prompt_accepts_any_plausible_unwritten_subject_but_not_reversed_marked_roles(self):
        prompt = gemini_client.buildGradePrompt("Anytime 私を 突き動かすの", "Japanese", [], "x",
                                                {"group": "TWICE", "song": "Breakthrough", "singers": []})
        self.assertIn("ANY plausible one is correct", prompt)
        self.assertIn("even if the song context makes another one likelier", prompt)
        self.assertIn("only as a hint", prompt)
        self.assertIn("Strictness applies only to roles the line actually MARKS", prompt)
        self.assertNotIn("often sung to a loved one", prompt)           # that bias pushed the grader toward "you"
        self.assertNotIn("swapping who does the action is not", prompt)   # the old wording read as "it != you" being an error

    def test_prompt_forbids_praising_copied_english_and_flattery(self):
        prompt = gemini_client.buildGradePrompt("Anytime 私を 突き動かすの", "Japanese", [], "x")
        self.assertIn("Copying them is NOT an achievement", prompt)
        self.assertIn("never list it in `got_right`", prompt)
        self.assertIn("No flattery", prompt)
        self.assertNotIn("kind but honest", prompt)        # "kind" invited the opening praise

    def test_got_right_notes_that_credit_copied_english_are_dropped(self):
        payload = json.dumps({
            "reference_translation": "Anytime, it drives me", "feedback": "f", "score": 5.0,
            "got_right": ["Retained 'Anytime' correctly", "Rendered the no-sa ending as a question",
                          "Used a natural English phrasing"],
            "missed": ["Reversed the roles of 私を"], "line_checks": [],
        })
        with mock.patch.object(gemini_client, "_generate", return_value=payload):
            result = gemini_client.gradeTranslation("Anytime 私を 突き動かすの", "Japanese", "Anytime I push myself",
                                                    client=object())
        self.assertEqual(result["got_right"], ["Rendered the no-sa ending as a question", "Used a natural English phrasing"])
        self.assertEqual(result["missed"], ["Reversed the roles of 私を"])

    def test_nothing_is_dropped_when_the_line_has_no_english(self):
        self.assertEqual(gemini_client._withoutCopiedEnglish(["Got 私を right"], "私を突き動かす"), ["Got 私を right"])

    def test_score_is_generated_last_so_the_checking_comes_first(self):
        # Scoring first let a lenient first impression stand (an unnatural phrase went unflagged), so the
        # schema must keep the analysis fields ahead of the score.
        order = list(gemini_client.GRADE_SCHEMA["properties"])
        self.assertEqual(order[-1], "score")
        self.assertLess(order.index("line_checks"), order.index("missed"))
        self.assertEqual(order[0], "reference_translation")

    def test_prompt_without_context_says_unknown_and_still_has_the_pronoun_rules(self):
        prompt = gemini_client.buildGradePrompt("食べる", "Japanese", [], "eat")
        self.assertIn("Song context: unknown.", prompt)
        self.assertIn("NEVER deduct for adding a pronoun", prompt)

    def test_prompt_for_a_line_with_no_english_says_so(self):
        prompt = gemini_client.buildGradePrompt("食べたくない", "Japanese", self.chunks, "x")
        self.assertIn("No part of the line is already English", prompt)

    def test_score_is_rounded_to_one_decimal_and_fields_pass_through(self):
        with mock.patch.object(gemini_client, "_generate", return_value=_GRADE) as gen:
            result = gemini_client.gradeTranslation(_MIXED, "Japanese", "Unpuzzle my lego, ...", client=object())
        self.assertEqual(result["score"], 7.8)
        self.assertIn("potential", result["feedback"])
        self.assertEqual(result["missed"], ["戻れない = can't go back"])
        self.assertLess(gen.call_args.kwargs["temperature"], 0.2)     # grading should be steady

    def test_out_of_range_scores_are_clamped(self):
        for raw, expected in ((12, 10.0), (-3, 0.0)):
            payload = json.dumps({"score": raw, "reference_translation": "r", "feedback": "f", "got_right": [], "missed": []})
            with mock.patch.object(gemini_client, "_generate", return_value=payload):
                self.assertEqual(gemini_client.gradeTranslation("食べる", "Japanese", "eat", client=object())["score"], expected)

    def test_blank_answer_and_all_english_line_never_reach_gemini(self):
        with mock.patch.object(gemini_client, "_generate") as gen:
            with self.assertRaises(gemini_client.GeminiError):
                gemini_client.gradeTranslation("食べる", "Japanese", "   ", client=object())
            with self.assertRaises(gemini_client.GeminiError) as ctx:
                gemini_client.gradeTranslation("Unpuzzle my lego", "Japanese", "x", client=object())
        gen.assert_not_called()
        self.assertIn("already English", str(ctx.exception))

    def test_missing_score_is_a_friendly_error(self):
        with mock.patch.object(gemini_client, "_generate", return_value=json.dumps({"feedback": "hm"})):
            with self.assertRaises(gemini_client.GeminiError):
                gemini_client.gradeTranslation("食べる", "Japanese", "eat", client=object())

    def test_grading_is_not_cached(self):
        with mock.patch.object(gemini_client, "_generate", return_value=_GRADE) as gen:
            gemini_client.gradeTranslation(_MIXED, "Japanese", "a", client=object())
            gemini_client.gradeTranslation(_MIXED, "Japanese", "a", client=object())
        self.assertEqual(gen.call_count, 2)


if __name__ == "__main__":
    unittest.main()


class ConjugationExplanationTests(unittest.TestCase):
    STEPS = [{"surface": "食べる", "label": "dictionary form"}, {"surface": "食べさせる", "label": "make / let someone do it (〜させる)"}]
    REPLY = {"meaning_en": "make someone eat", "steps": [
        {"surface": "食べる", "en": "to eat"}, {"surface": "食べさせる", "en": "make someone eat"}],
        "example": {"ja": "子供に野菜を食べさせる。", "en": "I make my child eat vegetables.", "zh": "我讓孩子吃蔬菜。"},
        "watch_out_en": ""}

    def setUp(self):
        self._origDir = gemini_client._CACHE_DIR
        gemini_client._CACHE_DIR = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(gemini_client._CACHE_DIR, ignore_errors=True)
        gemini_client._CACHE_DIR = self._origDir

    def _client(self, reply):
        calls = []

        class Models:
            def generate_content(_self, **kwargs):
                calls.append(kwargs)
                return type("R", (), {"text": json.dumps(reply, ensure_ascii=False)})()

        return type("C", (), {"models": Models()})(), calls

    def test_explains_caches_and_lists_the_given_steps_in_the_prompt(self):
        client, calls = self._client(self.REPLY)
        out = gemini_client.explainConjugation("食べる", "to eat", self.STEPS, client=client, model="m")
        self.assertEqual(out["example"]["zh"], "我讓孩子吃蔬菜。")
        self.assertNotIn("meaning_zh", out)
        self.assertFalse(out["cached"])
        self.assertIn("食べさせる  (make / let someone", calls[0]["contents"])
        again = gemini_client.explainConjugation("食べる", "to eat", self.STEPS, client=client, model="m")
        self.assertTrue(again["cached"])
        self.assertEqual(len(calls), 1)
        self.assertIsNotNone(gemini_client.cachedConjugation("食べる", "食べさせる", model="m"))

    def test_an_example_that_does_not_contain_the_form_is_dropped(self):
        client, _ = self._client({**self.REPLY, "example": {"ja": "食べない。", "en": "x", "zh": "x"}})
        out = gemini_client.explainConjugation("食べる", "", self.STEPS, client=client, model="m")
        self.assertEqual(out["example"]["ja"], "")

    def test_malformed_reply_is_a_readable_error(self):
        client, _ = self._client({"oops": 1})
        with self.assertRaises(gemini_client.GeminiError):
            gemini_client.explainConjugation("食べる", "", self.STEPS, client=client, model="m")
