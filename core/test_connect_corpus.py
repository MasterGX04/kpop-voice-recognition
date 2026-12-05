import random
import unittest

from core import connect_corpus as K
from core import connect_quiz


class BankTests(unittest.TestCase):
    def test_the_bank_exists_and_has_every_field_the_questions_need(self):
        rows = K.bank()
        self.assertGreater(len(rows), 300)
        for r in rows[:300]:
            for key in ("ja", "en", "a", "b", "link", "prev", "prevText", "level", "unknown"):
                self.assertIn(key, r)
            self.assertTrue(r["ja"].startswith(r["a"] + r["link"]), r["ja"])      # a + link + b spell the sentence
            self.assertTrue(r["ja"].endswith(r["b"]), r["ja"])

    def test_level_filter_narrows_the_pool(self):
        n5, n3, anyLevel = len(K.pool("N5")), len(K.pool("N3")), len(K.pool("any", maxUnknown=99))
        self.assertLess(n5, n3)
        self.assertLessEqual(n3, anyLevel)


class PickTests(unittest.TestCase):
    def test_every_pick_has_one_right_answer_and_no_synonym_or_also_fitting_option(self):
        rng = random.Random(1)
        made = 0
        for entry in K.pool("any", maxUnknown=99):
            q = K.buildPick(entry, rng)
            if q is None:
                continue
            made += 1
            texts = [c["text"] for c in q["choices"]]
            self.assertEqual(sum(c["correct"] for c in q["choices"]), 1)
            self.assertEqual(q["choices"][q["answerIndex"]]["text"], entry["link"])
            self.assertEqual(len(set(texts)), len(texts))
            classes = [K._CLASS_OF[t] for t in texts]
            self.assertEqual(len(set(classes)), len(classes), texts)     # one option per relation: no synonyms side by side
            if entry["link"] == "し":
                self.assertNotIn("から", texts)
            if entry["link"] in ("から", "ので"):
                self.assertNotIn("し", texts)
            self.assertGreaterEqual(len(texts), 3)
        self.assertGreater(made, 300)

    def test_a_pick_is_only_asked_when_the_english_carries_the_relation(self):
        for entry in K.pool("any", maxUnknown=99):
            if K.buildPick(entry, random.Random(5)):
                self.assertTrue(K.hasCue(entry), entry["en"])
        noCue = {"link": "から", "en": "Please return to your seats.", "a": "お願いだ", "b": "席に戻ってちょうだい。",
                 "ja": "お願いだから、席に戻ってちょうだい。", "prev": "助動詞/終止形-一般", "prevText": "だ"}
        self.assertIsNone(K.buildPick(noCue))

    def test_no_giveaway_のに_after_a_noun_or_だ(self):
        for entry in K.pool("any", maxUnknown=99):
            q = K.buildPick(entry, random.Random(2))
            if q and not K._plain(entry):
                self.assertNotIn("のに", [c["text"] for c in q["choices"]])

    def test_every_option_has_a_meaning_in_english_and_traditional_chinese(self):
        simplified = "还说这个没对为么时吗经开关后见语读应处边认让话"
        for link, (cls, en, zh, note) in K.PARTICLES.items():
            self.assertTrue(en and zh and note, link)
            self.assertEqual([ch for ch in zh + note if ch in simplified], [], link)


class NewConnectorTests(unittest.TestCase):
    def test_the_bank_covers_every_connector(self):
        links = {r["link"] for r in K.bank()}
        self.assertTrue({"から", "ので", "けど", "が", "のに", "し", "たら", "ば", "ながら", "ても"} <= links, links)

    def test_picks_only_blank_whole_particles_never_half_a_word(self):
        for entry in K.pool("any", maxUnknown=99):
            q = K.buildPick(entry, random.Random(4))
            if q:
                self.assertIn(entry["link"], K._PICKABLE)
                self.assertEqual(entry.get("aPlain", entry["a"]), entry["a"])        # what is before the blank is a clause as written

    def test_join_shows_the_first_clause_in_plain_form(self):
        seen = {}
        for entry in K.pool("any", maxUnknown=99):
            q = K.buildJoin(entry)
            if q:
                seen.setdefault(entry["link"], q)
                self.assertTrue(q["a"].endswith("。") and entry["aPlain"] in q["a"])
        for link in ("たら", "ば", "ながら", "ても", "ので", "のに"):
            self.assertIn(link, seen, link)
        self.assertNotEqual(seen["たら"]["a"], "")

    def test_dictionary_form_is_restored_before_a_changed_form_link(self):
        rows = {r["ja"]: r for r in K.bank()}
        self.assertEqual(rows["手伝うことがあれば、言ってね。"]["aPlain"], "手伝うことがある")
        self.assertEqual(rows["両親に知れたら面倒なことになるよ。"]["aPlain"], "両親に知れる")
        self.assertEqual(rows["私は音楽を聴きながら勉強することがよくある。"]["aPlain"], "私は音楽を聴く")

    def test_のに_and_ても_are_only_asked_when_the_english_shows_the_contrast(self):
        for entry in K.pool("any", maxUnknown=99):
            if entry["link"] in ("のに", "ても") and K.buildJoin(entry):
                self.assertTrue(K.hasCue(entry), entry["en"])
        purpose = next(r for r in K.bank() if r["link"] == "のに" and not K.hasCue(r))
        self.assertIsNone(K.buildJoin(purpose))

    def test_all_new_notes_are_traditional_chinese(self):
        simplified = "还说这个没对为么时吗经开关后见语读应处边认让话"
        for link in ("たら", "ば", "ながら", "ても"):
            cls, en, zh, note = K.PARTICLES[link]
            self.assertEqual([ch for ch in zh + note if ch in simplified], [], link)


class JoinTests(unittest.TestCase):
    def test_the_original_sentence_is_the_accepted_answer_and_grades_right(self):
        rng = random.Random(3)
        for entry in rng.sample(K.pool("any", maxUnknown=99), 60):
            q = K.buildJoin(entry)
            if q is None:
                continue
            self.assertTrue(connect_quiz.isCorrect(q["accepted"], q["answer"]))
            self.assertTrue(connect_quiz.isCorrect(q["accepted"], q["answer"].replace("、", "").replace("。", "")))
            self.assertIn(entry["link"], q["label"])

    def test_buildQuestion_sources(self):
        rng = random.Random(0)
        for kind in ("pick", "join"):
            q = connect_quiz.buildQuestion(kind, rng, source="corpus")
            self.assertTrue(q["key"].startswith(("corpus-", "gemini-")), q["key"])
            self.assertTrue("Tatoeba" in q["note"] or q["key"].startswith("gemini-"), q["note"])
            h = connect_quiz.buildQuestion(kind, rng, source="hand")
            self.assertFalse(h["key"].startswith("corpus-"))

    def test_questions_are_spread_across_particles_not_the_biggest_buckets(self):
        rng = random.Random(3)
        links = [connect_quiz.buildQuestion("join", rng, source="corpus", maxLevel="N1")["link"] for _ in range(300)]
        counts = {k: links.count(k) for k in set(links)}
        self.assertGreaterEqual(len(counts), 9)
        self.assertLess(max(counts.values()), 60)         # a plain draw would give たら ~25% (75 of 300)

    def test_the_same_particle_is_not_asked_twice_in_a_row_without_a_link(self):
        rng = random.Random(4)
        last = None
        for _ in range(60):
            link = connect_quiz.buildQuestion("pick", rng, source="corpus")["link"]
            self.assertNotEqual(link, last)
            last = link

    def test_a_retry_is_a_different_sentence_with_the_same_particle(self):
        rng = random.Random(6)
        for link in ("から", "けど", "が", "たら", "ても"):
            first = connect_quiz.buildQuestion("pick", rng, source="corpus", link=link)
            again = connect_quiz.buildQuestion("pick", rng, source="corpus", link=link)
            self.assertEqual((first["link"], again["link"]), (link, link))
            self.assertNotEqual(first["key"], again["key"])

    def test_a_link_that_cannot_be_blanked_comes_back_as_a_join(self):
        q = connect_quiz.buildQuestion("pick", random.Random(1), source="mix", link="たら")
        self.assertEqual((q["type"], q["link"]), ("join", "たら"))

    def test_an_unknown_link_still_gives_a_question(self):
        self.assertIn(connect_quiz.buildQuestion("mix", random.Random(1), link="nonsense")["type"], ("pick", "join"))


if __name__ == "__main__":
    unittest.main()
