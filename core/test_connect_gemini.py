import json
import os
import random
import tempfile
import unittest

import fugashi

from core import connect_corpus, connect_gemini, connect_quiz, gemini_client

VOCAB = [
    {"lemma": "疲れる", "meaning": {"status": "found", "gloss": ["to get tired"]}, "known": False, "suspended": False},
    {"lemma": "食べる", "meaning": {"status": "found", "gloss": ["to eat"]}, "known": True, "suspended": False},      # known: skipped
    {"lemma": "宿題", "meaning": {"status": "found", "gloss": ["homework"]}, "known": False, "suspended": True},      # suspended: skipped
    {"lemma": "凡ゆる", "meaning": {"status": "not_found"}, "known": False, "suspended": False},                       # no meaning: skipped
    {"lemma": "眠る", "meaning": {"status": "found", "gloss": ["to sleep", "to doze"]}, "known": False, "suspended": False},
]


class FakeClient:
    """Stands in for the Gemini client: hands back a canned JSON answer and records the prompt."""
    def __init__(self, items):
        self.items = items
        self.prompt = None


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.oldPath = connect_gemini._PATH
        self.oldCorpusPath = connect_corpus._GEMINI_PATH
        connect_gemini._PATH = connect_corpus._GEMINI_PATH = os.path.join(self.tmp.name, "gemini_sentences.json")
        connect_corpus.reload()
        self.tagger = fugashi.Tagger()
        self._gen = gemini_client._generate

    def tearDown(self):
        gemini_client._generate = self._gen
        connect_gemini._PATH, connect_corpus._GEMINI_PATH = self.oldPath, self.oldCorpusPath
        connect_corpus.reload()
        self.tmp.cleanup()

    def run_generate(self, items, **kw):
        client = FakeClient(items)

        def fake(c, model, prompt, schema=None, temperature=0.2):
            c.prompt = prompt
            return json.dumps({"sentences": c.items}, ensure_ascii=False)

        gemini_client._generate = fake
        result = connect_gemini.generate(VOCAB, client=client, tagger=self.tagger, rng=random.Random(1), **kw)
        return result, client

    def test_only_unknown_unsuspended_words_with_a_meaning_are_offered(self):
        words = connect_gemini.pickWords(VOCAB, 10, random.Random(0))
        self.assertEqual(sorted(w["lemma"] for w in words), ["疲れる", "眠る"])
        self.assertEqual([w["gloss"] for w in words if w["lemma"] == "眠る"], ["to sleep; to doze"])

    def test_good_sentences_are_kept_and_the_checker_drops_the_bad_ones(self):
        items = [
            {"link": "から", "ja": "疲れたから早く寝る。", "en": "I'm tired, so I'll sleep early.", "word": "疲れる"},      # fine
            {"link": "けど", "ja": "疲れたから早く寝る。", "en": "x", "word": ""},                                            # link is から, not けど
            {"link": "ので", "ja": "疲れたけど眠れない。", "en": "I'm tired but can't sleep.", "word": "疲れる"},            # says ので, has けど
            {"link": "から", "ja": "疲れた。それから寝る。", "en": "I'm tired. Then I sleep.", "word": ""},                    # no link inside one sentence
            {"link": "から", "ja": "I am tired だから寝る。", "en": "x", "word": ""},                                         # Latin letters
            {"link": "から", "ja": "疲れたから、眠いから寝る。", "en": "x", "word": ""},                                       # two links
            {"link": "ながら", "ja": "音楽を聞きながら勉強する。", "en": "I study while listening to music.", "word": "眠る"},
            {"link": "xx", "ja": "疲れたけど寝る。", "en": "x", "word": ""},                                                 # unknown link
            {"ja": "壊れた"},                                                                                                   # malformed
        ]
        result, client = self.run_generate(items, links=["から", "ながら"], per=2)
        self.assertEqual(result["added"], 2)
        self.assertEqual(result["rejected"], 7)
        self.assertEqual(result["byLink"], {"から": 1, "ながら": 1})
        self.assertIn("疲れる: to get tired", client.prompt)
        self.assertNotIn("食べる", client.prompt)                  # a known word is never offered
        stored = json.load(open(connect_gemini._PATH, encoding="utf-8"))
        self.assertEqual([r["source"] for r in stored], ["gemini", "gemini"])
        self.assertEqual(stored[1]["aPlain"], "音楽を聞く")           # rebuilt locally, never taken from Gemini

    def test_a_sentence_is_not_stored_twice(self):
        item = {"link": "から", "ja": "疲れたから早く寝る。", "en": "I'm tired, so I sleep early.", "word": "疲れる"}
        self.run_generate([item], links=["から"])
        second, _ = self.run_generate([item], links=["から"])
        self.assertEqual((second["added"], second["total"]), (0, 1))

    def test_questions_come_from_the_gemini_bank_and_say_so(self):
        self.run_generate([{"link": "から", "ja": "疲れたから早く寝る。", "en": "I'm tired, so I'll sleep early.", "word": "疲れる"}],
                          links=["から"])
        connect_corpus.reload()
        join = connect_quiz.buildQuestion("join", random.Random(0), source="gemini")
        self.assertTrue(join["key"].startswith("gemini-join:"))
        self.assertIn("Written by Gemini from your word 疲れる", join["note"])
        self.assertEqual(join["a"], "疲れた。")
        pick = connect_quiz.buildQuestion("pick", random.Random(0), source="gemini")
        self.assertTrue(pick["key"].startswith("gemini-pick:"))

    def test_no_words_left_is_a_clear_error(self):
        with self.assertRaises(gemini_client.GeminiError):
            connect_gemini.generate([{"lemma": "食べる", "meaning": {"status": "found", "gloss": ["x"]}, "known": True}],
                                    client=FakeClient([]), tagger=self.tagger)


if __name__ == "__main__":
    unittest.main()
