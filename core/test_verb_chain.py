"""Tests for core/verb_chain.py, core/grammar_quiz.py and core/grammar_tally.py. Run with:
    python -m unittest core.test_verb_chain -v"""

import os
import random
import shutil
import tempfile
import unittest

from core import grammar_quiz, grammar_starred, grammar_tally, verb_chain as V

V1, GU, GMU, GKU, GSU, GIKU, VS, VK, ADJ = (("v1",), ("v5", "う"), ("v5", "む"), ("v5", "く"), ("v5", "す"),
                                              ("v5-iku",), ("vs",), ("vk",), ("adj-i",))


class GoldenFormTests(unittest.TestCase):
    """Surfaces written out by hand (not produced by the code under test)."""

    CASES = [
        ("食べる", V1, ("causative", "passive", "negative"), "past", "食べさせられなかった"),
        ("飲む", GMU, ("causative", "passive"), "past", "飲ませられた"),
        ("飲む", GMU, ("potential",), "dict", "飲める"),
        ("飲む", GMU, ("causative",), "dict", "飲ませる"),
        ("書く", GKU, ("passive",), "dict", "書かれる"),
        ("食べる", V1, ("passive",), "dict", "食べられる"),
        ("来る", VK, ("passive",), "dict", "来られる"),
        ("来る", VK, ("negative",), "past", "来なかった"),
        ("愛する", VS, ("passive",), "dict", "愛される"),
        ("愛する", VS, ("causative",), "dict", "愛させる"),
        ("愛する", VS, ("negative",), "dict", "愛しない"),
        ("行く", GIKU, (), "te", "行って"),
        ("行く", GIKU, (), "past", "行った"),
        ("泳ぐ", ("v5", "ぐ"), (), "past", "泳いだ"),
        ("書く", GKU, (), "te", "書いて"),
        ("話す", GSU, (), "past", "話した"),
        ("買う", GU, ("negative",), "te", "買わなくて"),
        ("死ぬ", ("v5", "ぬ"), ("teoku",), "past", "死んでおいた"),
        ("読む", GMU, ("teiru",), "dict", "読んでいる"),
        ("食べる", V1, ("teshimau",), "past", "食べてしまった"),
        ("見る", V1, ("temiru",), "dict", "見てみる"),
        ("食べる", V1, ("desiderative", "negative"), "past", "食べたくなかった"),
        ("食べる", V1, ("causative", "desiderative"), "dict", "食べさせたい"),
        ("食べる", V1, ("negative",), "conditional", "食べなければ"),
        ("食べる", V1, ("polite",), "masendeshita", "食べませんでした"),
        ("飲む", GMU, ("polite",), "mashou", "飲みましょう"),
        ("飲む", GMU, (), "volitional", "飲もう"),
        ("食べる", V1, (), "volitional", "食べよう"),
        ("食べる", V1, (), "imperative", "食べろ"),
        ("飲む", GMU, (), "conditional", "飲めば"),
        ("美しい", ADJ, ("negative",), "past", "美しくなかった"),
        ("美しい", ADJ, (), "conditional", "美しければ"),
        ("美しい", ADJ, (), "te", "美しくて"),
        ("美しい", ADJ, (), "adverbial", "美しく"),
    ]

    def test_every_case_matches_the_hand_written_surface(self):
        for lemma, cls, ops, term, want in self.CASES:
            chain = V.build(lemma, cls, ops, term)
            self.assertIsNotNone(chain, (lemma, ops, term))
            self.assertEqual(chain.surface, want, (lemma, ops, term))

    def test_the_tagger_agrees_with_every_golden_case(self):
        for lemma, cls, ops, term, want in self.CASES:
            self.assertTrue(V.verifyChain(V.build(lemma, cls, ops, term)), want)

    def test_labels_name_each_ending_in_order(self):
        chain = V.build("食べる", V1, ("causative", "passive", "negative"), "past")
        self.assertEqual(chain.labels, [V.OP_LABELS["causative"], V.OP_LABELS["passive"], V.OP_LABELS["negative"], V.TERMINAL_LABELS["past"]])
        self.assertEqual(chain.points, ["causative", "passive", "negative", "past"])

    def test_ichidan_passive_is_labelled_passive_or_potential(self):
        # 食べられる is passive, potential and honorific at once, so a single label carries all three
        self.assertEqual(V.build("食べる", V1, ("passive",), "dict").labels, [V.OP_LABELS["passivePotential"]])
        self.assertEqual(V.build("書く", GKU, ("passive",), "dict").labels, [V.OP_LABELS["passive"]])

    def test_unsupported_combinations_return_none(self):
        self.assertIsNone(V.build("食べる", V1, ("potential",), "dict"))     # ichidan potential is the passive form
        self.assertIsNone(V.build("愛する", VS, ("potential",), "dict"))
        self.assertIsNone(V.build("飲む", GMU, (), "adverbial"))
        self.assertIsNone(V.build("美しい", ADJ, ("causative",), "dict"))
        self.assertIsNone(V.build("飲む", GMU, (), "masu"))                   # polite terminals need the polite op

    def test_breakdown_pieces_join_back_to_the_surface(self):
        chain = V.build("食べる", V1, ("causative", "passive", "negative"), "past")
        self.assertEqual("".join(t for t, _b, _l in chain.morphs), chain.surface)
        self.assertEqual([t for t, _b, _l in chain.morphs], ["食べ", "させ", "られ", "なかっ", "た"])


class ClassifyTests(unittest.TestCase):
    def test_classes(self):
        self.assertEqual(V.classify(["Godan verb with 'mu' ending"], "飲む"), ("v5", "む"))
        self.assertEqual(V.classify(["Kuru verb - special class"], "来る"), ("vk",))
        self.assertEqual(V.classify(["Kuru verb - special class"], "くる"), ("vk",))         # kana spelling is supported too
        self.assertEqual(V.classify(["adjective (keiyoushi)"], "美しい"), ("adj-i",))
        self.assertIsNone(V.classify(["noun (common) (futsuumeishi)"], "手紙"))


class QuestionTests(unittest.TestCase):
    def _q(self, lemma, cls, direction, seed=1, level=None):
        return V.buildQuestion(lemma, cls, direction=direction, level=level, rng=random.Random(seed))

    def test_parse_question_shape(self):
        for seed in range(15):
            q = self._q("食べる", V1, "parse", seed)
            self.assertIsNotNone(q)
            self.assertEqual(q["type"], "parse")
            self.assertEqual(sum(c["correct"] for c in q["choices"]), 1)
            self.assertEqual(q["choices"][q["answerIndex"]]["text"], q["breakdown"] and
                             q["choices"][q["answerIndex"]]["text"])
            self.assertEqual(q["prompt"], q["surface"])
            self.assertGreaterEqual(len(q["choices"]), 3)
            texts = [c["text"] for c in q["choices"]]
            self.assertEqual(len(texts), len(set(texts)))

    def test_build_question_options_are_distinct_valid_surfaces(self):
        for seed in range(15):
            q = self._q("飲む", GMU, "build", seed)
            self.assertEqual(q["type"], "build")
            surfaces = [c["text"] for c in q["choices"]]
            self.assertEqual(len(surfaces), len(set(surfaces)))
            self.assertEqual(q["choices"][q["answerIndex"]]["text"], q["surface"])
            self.assertIn("→", q["prompt"])                     # "飲む  →  causative → past"
            self.assertNotIn(q["surface"], q["prompt"])             # the answer is never in the question

    def test_wrong_options_never_share_the_answers_surface(self):
        for lemma, cls in (("食べる", V1), ("飲む", GMU), ("美しい", ADJ), ("来る", VK)):
            for seed in range(10):
                q = self._q(lemma, cls, "parse", seed)
                if q is None:
                    continue
                for c in q["choices"]:
                    if not c["correct"]:
                        self.assertNotEqual(c["why"], q["surface"])

    def test_level_one_keeps_the_target_short(self):
        for seed in range(15):
            q = self._q("食べる", V1, "parse", seed, level=1)
            self.assertLessEqual(len(q["points"]), 2)

    def test_answer_is_always_a_chain_the_tagger_agrees_with(self):
        for seed in range(10):
            q = self._q("書く", GKU, "build", seed)
            self.assertIsNotNone(q)
            # re-derive the chain from the question's own points and confirm the tagger agrees
            ops = tuple(p for p in q["points"] if p in V.OP_LABELS)
            terms = [p for p in q["points"] if p in V.TERMINAL_LABELS]
            chain = V.build("書く", GKU, ops, terms[0] if terms else "dict")
            self.assertEqual(chain.surface, q["surface"])
            self.assertTrue(V.verifyChain(chain))

    def test_breakdown_and_notes_teach_the_formation(self):
        q = self._q("食べる", V1, "parse", 3)
        self.assertTrue(all(b["text"] and b["label"] for b in q["breakdown"]))
        self.assertEqual("".join(b["text"] for b in q["breakdown"]), q["surface"])
        self.assertTrue(q["notes"])

    def test_seeded_rng_is_reproducible(self):
        self.assertEqual(self._q("食べる", V1, "parse", 7), self._q("食べる", V1, "parse", 7))

    def test_a_chain_the_tagger_rejects_is_never_asked(self):
        # 出る + causative + past = 出させた is a valid form, but UniDic cuts that surface as 出さ + せ + た (reading it as
        # 出す), so the rules and the tagger disagree and the chain must never be asked
        chain = V.build("出る", V1, ("causative",), "past")
        self.assertEqual(chain.surface, "出させた")
        self.assertFalse(V.verifyChain(chain))
        for seed in range(40):
            q = self._q("出る", V1, "build", seed)
            if q:
                self.assertNotEqual(q["surface"], "出させた")


class EnumerationTests(unittest.TestCase):
    def test_every_enumerated_chain_builds_for_each_class(self):
        for cls, lemma in ((V1, "食べる"), (GMU, "飲む"), (GIKU, "行く"), (VS, "愛する"), (VK, "来る"), (ADJ, "美しい")):
            pairs = V.enumerate_chains(cls)
            self.assertTrue(pairs)
            built = [V.build(lemma, cls, ops, term) for ops, term in pairs]
            self.assertEqual(sum(c is None for c in built), 0, (lemma, [p for p, c in zip(pairs, built) if c is None][:3]))

    def test_no_enumerated_chain_is_longer_than_three_endings(self):
        for ops, _term in V.enumerate_chains(GMU):
            self.assertLessEqual(len(ops), 3)


class GrammarQuizTests(unittest.TestCase):
    def test_only_words_that_can_be_conjugated_are_used(self):
        words = dict(grammar_quiz.usableWords(["食べる", "飲む", "手紙", "美しい", "存在しない語"]))
        self.assertEqual(set(words), {"食べる", "飲む", "美しい"})

    def test_question_comes_from_the_learners_own_words(self):
        for seed in range(10):
            q = grammar_quiz.buildGrammarQuestion(["食べる", "飲む"], rng=random.Random(seed), kuruShare=0)
            self.assertIn(q["lemma"], ("食べる", "飲む"))

    def test_the_kuru_family_is_only_a_taste_of_the_questions(self):
        rng = random.Random(3)
        hits = sum(grammar_quiz.buildGrammarQuestion(["食べる", "飲む"], rng=rng)["lemma"] in grammar_quiz.KURU_FAMILY
                   for _ in range(600))
        self.assertTrue(0.02 < hits / 600 < 0.12)

    def test_a_saved_kuru_verb_does_not_add_to_the_kuru_share(self):
        rng = random.Random(5)
        hits = sum("来る" in grammar_quiz.buildGrammarQuestion(["食べる", "飲む", "来る", "持って来る"], rng=rng)["lemma"]
                   for _ in range(600))
        self.assertTrue(hits / 600 < 0.12)

    def test_dekiru_is_regular_and_gets_no_kuru_note(self):
        q = grammar_quiz.buildGrammarQuestion(["出来る"], rng=random.Random(1), kuruShare=0)
        self.assertEqual(q["lemma"], "出来る")
        self.assertTrue(any("regular ichidan" in n for n in q["notes"]))
        self.assertFalse(any(n.startswith("来る is irregular") for n in q["notes"]))

    def test_none_when_there_is_nothing_to_quiz(self):
        self.assertIsNone(grammar_quiz.buildGrammarQuestion(["手紙", "時間"]))
        self.assertIsNone(grammar_quiz.buildGrammarQuestion([]))


class GradeTests(unittest.TestCase):
    """Typed answers (core/grammar_grade.py): sound slips forgiven, a changed grammar point costs points."""
    ASKED = ("味わう", ["causative", "negative"], "past")        # 味わわせなかった

    def grade(self, typed):
        return grammar_quiz.gradeAnswer(*self.ASKED, typed)

    def test_exact_and_kana_spelling_are_full_marks(self):
        self.assertEqual(self.grade("味わわせなかった")["score"], 100)
        self.assertEqual(self.grade("あじわわせなかった")["score"], 100)
        self.assertEqual(self.grade(" 味わわせなかった ")["verdict"], "perfect")

    def test_voicing_slips_are_forgiven_with_a_small_deduction(self):
        r = self.grade("味わわせなかっだ")                       # だ for た
        self.assertEqual((r["verdict"], r["score"]), ("typo", 95))
        self.assertEqual(r["slips"], [{"typed": "だ", "expected": "た"}])
        self.assertEqual(r["wrongPoints"], [])
        r = self.grade("味わわぜなかった")                       # ぜ for せ (s/z)
        self.assertEqual(r["verdict"], "typo")
        self.assertGreaterEqual(r["score"], 80)

    def test_slip_penalty_is_capped(self):
        r = grammar_quiz.gradeAnswer("読む", [], "te", "よんで")
        self.assertEqual(r["score"], 100)
        r = grammar_quiz.gradeAnswer("食べる", ["causative", "negative"], "past", "たべざぜなかっだ")
        self.assertGreaterEqual(r["score"], 100 - 20)

    def test_a_different_real_form_loses_points_and_names_what_was_written(self):
        r = self.grade("味わわせない")                          # past dropped
        self.assertEqual(r["verdict"], "otherForm")
        self.assertLess(r["score"], 65)
        self.assertEqual(r["rightPoints"], ["causative", "negative"])
        self.assertEqual(r["wrongPoints"], ["past"])
        self.assertIn(V.OP_LABELS["negative"], r["matched"])
        te = self.grade("味わわせなくて")                       # te-form instead of past
        self.assertEqual(te["wrongPoints"], ["past"])
        self.assertLess(te["score"], 65)

    def test_losing_more_grammar_scores_lower(self):
        self.assertLess(self.grade("味わわなかった")["score"], 65)
        self.assertGreater(self.grade("味わわせない")["score"], self.grade("味わう")["score"])

    def test_an_unknown_form_gets_partial_credit_but_counts_as_missed(self):
        r = self.grade("味わわせなかっ")                        # last kana missing
        self.assertIn(r["verdict"], ("close", "wrong"))
        self.assertLessEqual(r["score"], 85)
        self.assertEqual(r["wrongPoints"], ["causative", "negative", "past"])
        self.assertLess(self.grade("たべた")["score"], 30)

    def test_empty_answer(self):
        r = self.grade("")
        self.assertEqual((r["score"], r["verdict"]), (0, "empty"))

    def test_explanation_steps_grow_one_ending_at_a_time(self):
        steps = grammar_quiz.explanationSteps(*self.ASKED)
        self.assertEqual([s["surface"] for s in steps], ["味わう", "味わわせる", "味わわせない", "味わわせなかった"])

    def test_polite_chain_has_no_dangling_steps(self):
        steps = grammar_quiz.explanationSteps("食べる", ["polite"], "masen")
        self.assertEqual([s["surface"] for s in steps], ["食べる", "食べません"])

    def test_typed_question_hides_the_options(self):
        q = grammar_quiz.buildGrammarQuestion(["食べる", "飲む"], rng=random.Random(3))
        self.assertEqual(q["type"], "build")
        self.assertNotIn("choices", q)
        self.assertEqual(q["prompt"], q["lemma"])
        self.assertTrue(q["steps"])
        self.assertEqual(grammar_quiz.gradeAnswer(q["lemma"], q["ops"], q["terminal"], q["surface"])["score"], 100)


class StarredFormTests(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmp = tempfile.mkdtemp()
        os.chdir(self._tmp)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_star_and_unstar_round_trip(self):
        grammar_starred.setStarred(["negative"], "conditional", True)
        grammar_starred.setStarred(["negative"], "conditional", True)       # starring twice is harmless
        rows = grammar_starred.listStarred()
        self.assertEqual([(r["key"], r["ops"], r["terminal"]) for r in rows],
                         [("negative|conditional", ["negative"], "conditional")])
        grammar_starred.setStarred(["negative"], "conditional", False)
        self.assertEqual(grammar_starred.listStarred(), [])

    def test_only_mode_asks_nothing_but_the_starred_form(self):
        starred = {V.formKey(("negative",), "conditional")}
        cls = ("adj-i",)
        for seed in range(10):
            q = V.buildQuestion("高い", cls, direction="build", level=1, rng=random.Random(seed),
                                starred=starred, starredMode="only")
            self.assertEqual((q["ops"], q["terminal"]), (["negative"], "conditional"))   # even though level 1 caps at one ending

    def test_only_mode_returns_none_when_the_word_cannot_take_the_form(self):
        self.assertIsNone(V.buildQuestion("高い", ("adj-i",), direction="build", rng=random.Random(1),
                                          starred={V.formKey(("causative",), "past")}, starredMode="only"))

    def test_favour_mode_asks_starred_form_more_often(self):
        starred = {V.formKey(("negative",), "conditional")}
        hits = sum(1 for seed in range(60)
                   if (q := V.buildQuestion("静か", ("adj-na",), direction="build", rng=random.Random(seed),
                                            starred=starred, starredMode="favour"))
                   and q["terminal"] == "conditional" and q["ops"] == ["negative"])
        self.assertGreater(hits, 20)          # unstarred, 1 form in ~16 would give ~4


class TallyTests(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmp = tempfile.mkdtemp()
        os.chdir(self._tmp)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_record_counts_each_point_once_per_answer(self):
        grammar_tally.record(["causative", "passive", "past", "past"], True, nowTs=100)
        grammar_tally.record(["causative", "past"], False, nowTs=200)
        rows = {r["point"]: r for r in grammar_tally.stats()}
        self.assertEqual((rows["causative"]["right"], rows["causative"]["wrong"]), (1, 1))
        self.assertEqual((rows["passive"]["right"], rows["passive"]["wrong"]), (1, 0))
        self.assertEqual((rows["past"]["right"], rows["past"]["wrong"]), (1, 1))     # not double counted
        self.assertEqual(rows["causative"]["lastTs"], 200)

    def test_stats_list_the_weakest_first_with_readable_labels(self):
        grammar_tally.record(["negative"], True)
        grammar_tally.record(["negative"], True)
        grammar_tally.record(["causative"], False)
        grammar_tally.record(["te"], True)
        grammar_tally.record(["te"], False)
        rows = grammar_tally.stats()
        self.assertEqual([r["point"] for r in rows], ["causative", "te", "negative"])
        self.assertEqual(rows[0]["label"], V.OP_LABELS["causative"])
        self.assertAlmostEqual(rows[1]["accuracy"], 0.5)

    def test_record_with_no_points_is_a_no_op(self):
        grammar_tally.record([], True)
        self.assertEqual(grammar_tally.stats(), [])


if __name__ == "__main__":
    unittest.main()


class IrregularAndNaAdjectiveTests(unittest.TestCase):
    """suru-nouns (onyomi compounds), な-adjectives and the irregular verbs added to the Grammar quiz."""

    def surfaces(self, lemma):
        found = grammar_quiz.classifyLemma(lemma)
        self.assertIsNotNone(found, lemma)
        q, cls = found
        return q, {(c.ops, c.terminal): c for c in V.allChains(q, cls)}

    def test_a_noun_that_takes_suru_is_quizzed_as_the_verb(self):
        q, chains = self.surfaces("勉強")
        self.assertEqual(q, "勉強する")
        self.assertEqual(chains[((), "past")].surface, "勉強した")
        self.assertEqual(chains[(("negative",), "past")].surface, "勉強しなかった")
        self.assertEqual(chains[(("causative",), "dict")].surface, "勉強させる")
        self.assertTrue(V.verifyChain(chains[(("negative",), "past")]))     # the tagger cuts 勉強 + し, merged before comparing
        self.assertEqual(grammar_quiz.usableWords(["勉強", "勉強する"]), [("勉強する", ("vs",))])    # no duplicate
        self.assertEqual(grammar_quiz.glossFor("勉強する"), grammar_quiz.glossFor("勉強"))

    def test_na_adjective_forms_and_alternative_spellings(self):
        q, chains = self.surfaces("静か")
        self.assertEqual(chains[((), "past")].surface, "静かだった")
        self.assertEqual(chains[((), "attributive")].surface, "静かな")
        self.assertEqual(chains[((), "adverbial")].surface, "静かに")
        self.assertEqual(chains[(("negative",), "dict")].surface, "静かではない")
        self.assertIn("静かじゃない", chains[(("negative",), "dict")].alts)
        self.assertEqual(chains[(("negative",), "deshita")].surface, "静かではありませんでした")
        self.assertEqual("".join(m[0] for m in chains[(("negative",), "past")].morphs), "静かではなかった")

    def test_na_adjective_answer_accepts_either_negative_spelling(self):
        for typed in ("静かではなかった", "静かじゃなかった", "しずかじゃなかった"):
            r = grammar_quiz.gradeAnswer("静か", ["negative"], "past", typed)
            self.assertEqual(r["score"], 100, typed)
        wrong = grammar_quiz.gradeAnswer("静か", ["negative"], "past", "静かだった")       # lost the negative
        self.assertEqual(wrong["wrongPoints"], ["negative"])
        self.assertLess(wrong["score"], 65)

    def test_words_that_are_not_regular_na_adjectives_are_left_out(self):
        self.assertIsNone(grammar_quiz.classifyLemma("同じ"))         # drops な before a noun
        self.assertIsNone(grammar_quiz.classifyLemma("小さな"))

    def test_aru_negative_is_the_word_nai(self):
        q, chains = self.surfaces("有る")
        self.assertEqual(chains[(("negative",), "dict")].surface, "ない")
        self.assertEqual(chains[(("negative",), "past")].surface, "なかった")
        self.assertEqual(chains[(("negative",), "past")].ops, ("negative",))
        self.assertTrue(V.verifyChain(chains[(("negative",), "past")]))
        self.assertEqual(grammar_quiz.gradeAnswer("有る", ["negative"], "past", "なかった")["score"], 100)

    def test_kana_kuru_changes_its_stem(self):
        q, chains = self.surfaces("くる")
        self.assertEqual(chains[((), "past")].surface, "きた")
        self.assertEqual(chains[(("negative",), "dict")].surface, "こない")
        self.assertEqual(chains[((), "conditional")].surface, "くれば")

    def test_honorific_verb_polite_stem_ends_in_i(self):
        q, chains = self.surfaces("くださる")
        self.assertEqual(chains[(("polite",), "masu")].surface, "くださいます")
        self.assertEqual(chains[((), "past")].surface, "くださった")
        self.assertEqual(chains[(("negative",), "dict")].surface, "くださらない")

    def test_special_u_verb_te_form_keeps_u(self):
        q, chains = self.surfaces("問う")
        self.assertEqual(chains[((), "te")].surface, "問うて")
        self.assertEqual(chains[(("negative",), "dict")].surface, "問わない")

    def test_u_onbin_exceptions_use_uta_regardless_of_jmdict_tags(self):
        for lemma in ("問う", "乞う", "請う", "厭う"):
            q, chains = self.surfaces(lemma)
            self.assertEqual(chains[((), "past")].surface, lemma + "た", lemma)
            self.assertEqual(chains[((), "te")].surface, lemma + "て", lemma)

    def test_ii_uses_yo_for_every_form_but_the_dictionary_form(self):
        q, chains = self.surfaces("いい")
        self.assertEqual(chains[((), "past")].surface, "よかった")
        self.assertEqual(chains[(("negative",), "dict")].surface, "よくない")

    def test_every_new_class_builds_and_each_question_is_typed(self):
        for lemma in ("勉強", "静か", "有る", "くる", "くださる", "問う", "いい"):
            q = grammar_quiz.buildGrammarQuestion([lemma], rng=random.Random(5))
            self.assertIsNotNone(q, lemma)
            self.assertNotIn("choices", q)
            self.assertEqual(grammar_quiz.gradeAnswer(q["lemma"], q["ops"], q["terminal"], q["surface"])["score"], 100)


class ArchaicAndColloquialTests(unittest.TestCase):
    """Edge cases found in the saved lyrics: 得る, ずる verbs, 為る, 呉れる, ず / ぬ negatives, てる / ちゃう, ら抜き."""

    def chains(self, lemma):
        q, cls = grammar_quiz.classifyLemma(lemma)
        return q, {(c.ops, c.terminal): c for c in V.allChains(q, cls)}

    def test_eru_conjugates_like_ichidan_and_accepts_the_uru_reading(self):
        q, c = self.chains("得る")
        self.assertEqual(c[(("negative",), "dict")].surface, "得ない")
        self.assertEqual(c[((), "past")].surface, "得た")
        self.assertIn("うる", c[((), "dict")].alts)
        for typed in ("得る", "うる", "える"):
            self.assertEqual(grammar_quiz.gradeAnswer("得る", [], "dict", typed)["score"], 100, typed)
        self.assertEqual(grammar_quiz.gradeAnswer("得る", ["negative"], "dict", "えない")["score"], 100)

    def test_zuru_verbs_are_quizzed_in_their_modern_jiru_spelling(self):
        self.assertEqual(grammar_quiz.classifyLemma("信ずる"), ("信じる", ("v1",)))
        self.assertEqual(grammar_quiz.classifyLemma("感ずる"), ("感じる", ("v1",)))
        self.assertEqual(grammar_quiz.usableWords(["信ずる", "信じる"]), [("信じる", ("v1",))])        # no duplicate

    def test_kanji_spellings_of_suru_and_kureru_map_to_kana(self):
        self.assertEqual(grammar_quiz.classifyLemma("為る"), ("する", ("vs",)))
        q, c = self.chains("呉れる")
        self.assertEqual(q, "くれる")
        self.assertEqual(c[((), "imperative")].surface, "くれ")             # not くれろ
        q, c = self.chains("下さる")
        self.assertEqual(c[((), "imperative")].surface, "下さい")

    def test_zu_and_nu_negatives(self):
        q, c = self.chains("知る")
        self.assertEqual(c[((), "zu")].surface, "知らず")
        self.assertEqual(c[((), "zuni")].surface, "知らずに")
        self.assertEqual(c[((), "nu")].surface, "知らぬ")
        self.assertTrue(V.verifyChain(c[((), "zuni")]))
        q, c = self.chains("勉強")
        self.assertEqual(c[((), "zu")].surface, "勉強せず")                 # する -> せず
        q, c = self.chains("来る")
        self.assertEqual(c[((), "zu")].surface, "来ず")

    def test_ichidan_and_godan_zu(self):
        q, c = self.chains("食べる")
        self.assertEqual(c[((), "zu")].surface, "食べず")
        self.assertEqual(c[(("causative",), "zu")].surface, "食べさせず")
        q, c = self.chains("言う")
        self.assertEqual(c[(("potential",), "zuni")].surface, "言えずに")

    def test_contractions_are_accepted_as_the_same_grammar(self):
        q, c = self.chains("食べる")
        self.assertIn("食べてる", c[(("teiru",), "dict")].alts)
        self.assertIn("食べてなかった", c[(("teiru", "negative"), "past")].alts)
        self.assertIn("食べちゃった", c[(("teshimau",), "past")].alts)
        self.assertIn("食べとく", c[(("teoku",), "dict")].alts)
        q, c = self.chains("飲む")
        self.assertIn("飲んでる", c[(("teiru",), "dict")].alts)
        self.assertIn("飲んじゃった", c[(("teshimau",), "past")].alts)
        self.assertIn("飲んどく", c[(("teoku",), "dict")].alts)
        self.assertEqual(grammar_quiz.gradeAnswer("飲む", ["teiru"], "past", "のんでた")["score"], 100)
        self.assertEqual(grammar_quiz.gradeAnswer("飲む", ["teshimau"], "past", "飲んじゃった")["score"], 100)

    def test_ra_nuki_is_accepted_for_the_can_do_it_reading_only(self):
        q, c = self.chains("食べる")
        self.assertIn("食べれる", c[(("passive",), "dict")].alts)
        self.assertEqual(grammar_quiz.gradeAnswer("食べる", ["passive"], "dict", "食べれる")["score"], 100)
        q, c = self.chains("書く")
        self.assertEqual(c[(("passive",), "dict")].alts, ())                # godan: 書かれる has no ら to drop

    def test_a_verb_missing_from_jmdict_is_classed_from_the_tagger(self):
        self.assertEqual(grammar_quiz.classifyLemma("巡り巡る"), ("巡り巡る", ("v5", "る")))
        self.assertEqual(grammar_quiz.classifyLemma("ふざける"), ("ふざける", ("v1",)))
        self.assertIsNone(grammar_quiz.classifyLemma("もっと"))              # an adverb is not guessed into a verb

    def test_question_notes_explain_the_odd_words(self):
        q = grammar_quiz.buildGrammarQuestion(["得る"], rng=random.Random(1), kuruShare=0)
        self.assertTrue(any("うる" in n for n in q["notes"]))


class ObligationAndFavourTests(unittest.TestCase):
    """〜なければならない / 〜てはいけない with their casual shortenings, the give / receive helpers, and ござる."""

    def chains(self, lemma):
        q, cls = grammar_quiz.classifyLemma(lemma)
        return {(c.ops, c.terminal): c for c in V.allChains(q, cls)}

    def grade(self, lemma, ops, term, typed):
        return grammar_quiz.gradeAnswer(lemma, ops, term, typed)

    def test_must_has_one_main_spelling_and_the_casual_ones_as_alternatives(self):
        c = self.chains("食べる")[(("must",), "dict")]
        self.assertEqual(c.surface, "食べなければならない")
        for alt in ("食べなくてはならない", "食べなければいけない", "食べなきゃ", "食べなきゃいけない", "食べなくちゃ",
                    "食べなくちゃだめ", "食べないといけない"):
            self.assertIn(alt, c.alts, alt)
        past = self.chains("食べる")[(("must",), "past")]
        self.assertEqual(past.surface, "食べなければならなかった")
        self.assertIn("食べなきゃいけなかった", past.alts)

    def test_every_casual_must_spelling_scores_full_marks(self):
        for typed in ("食べなきゃ", "たべなくちゃ", "食べなきゃいけない", "食べないといけない", "食べなければならない"):
            self.assertEqual(self.grade("食べる", ["must"], "dict", typed)["score"], 100, typed)
        self.assertEqual(self.grade("飲む", ["must"], "past", "飲まなきゃいけなかった")["score"], 100)

    def test_must_keeps_its_grammar_points(self):
        q = self.chains("食べる")[(("causative", "must"), "dict")]
        self.assertEqual(q.surface, "食べさせなければならない")
        self.assertEqual(q.points, ["causative", "must"])
        r = self.grade("食べる", ["causative", "must"], "dict", "食べなければならない")      # causative lost
        self.assertEqual(r["verdict"], "otherForm")
        self.assertEqual(r["wrongPoints"], ["causative"])

    def test_must_not_uses_te_plus_wa_and_contracts_to_cha(self):
        c = self.chains("飲む")[(("mustnt",), "dict")]
        self.assertEqual(c.surface, "飲んではいけない")
        self.assertIn("飲んじゃいけない", c.alts)                  # では -> じゃ
        self.assertIn("飲んじゃだめ", c.alts)
        c = self.chains("食べる")[(("mustnt",), "dict")]
        self.assertIn("食べちゃいけない", c.alts)                  # ては -> ちゃ
        for typed in ("食べちゃだめ", "食べてはいけない", "たべちゃいけない"):
            self.assertEqual(self.grade("食べる", ["mustnt"], "dict", typed)["score"], 100, typed)
        self.assertEqual(self.grade("飲む", ["mustnt"], "past", "飲んじゃいけなかった")["score"], 100)
        self.assertLess(self.grade("食べる", ["mustnt"], "dict", "食べてもいい")["score"], 100)    # permission, not a ban

    def test_obligation_is_only_built_for_plain_and_causative_verbs(self):
        q, cls = grammar_quiz.classifyLemma("美しい")
        self.assertIsNone(V.build(q, cls, ("must",), "dict"))
        self.assertIsNone(V.build("食べる", V1, ("passive", "must"), "dict"))
        self.assertIsNone(V.build("食べる", V1, ("must",), "te"))

    def test_give_and_receive_helpers_and_tageru(self):
        c = self.chains("食べる")
        self.assertEqual(c[(("teageru",), "dict")].surface, "食べてあげる")
        self.assertEqual(c[(("tekureru",), "past")].surface, "食べてくれた")
        self.assertEqual(c[(("temorau",), "past")].surface, "食べてもらった")
        self.assertIn("食べたげる", c[(("teageru",), "dict")].alts)
        self.assertEqual(self.chains("飲む")[(("teageru",), "dict")].alts, ("飲んだげる",))
        self.assertEqual(self.grade("飲む", ["teageru"], "dict", "飲んだげる")["score"], 100)
        self.assertTrue(V.verifyChain(c[(("temorau",), "past")]))
        self.assertNotIn((("passive", "teageru"), "dict"), c)       # 食べられてあげる is not natural

    def test_gozaru_survives_only_as_gozaimasu(self):
        c = self.chains("ござる")
        self.assertEqual({k for k in c}, {(("polite",), t) for t in ("masu", "masen", "mashita", "masendeshita")})
        self.assertEqual(c[(("polite",), "masu")].surface, "ございます")
        self.assertEqual(c[(("polite",), "masen")].surface, "ございません")
        self.assertEqual(c[(("polite",), "masendeshita")].surface, "ございませんでした")
        self.assertTrue(all(V.verifyChain(x) for x in c.values()))
        self.assertEqual(grammar_quiz.classifyLemma("御座る")[1][:3], ("v5", "る", "hon"))
        self.assertEqual(self.grade("ござる", ["polite"], "masu", "ございます")["score"], 100)

    def test_the_other_honorific_verbs_keep_i_in_the_masu_stem_and_command(self):
        for lemma, masu, imp in (("いらっしゃる", "いらっしゃいます", "いらっしゃい"), ("おっしゃる", "おっしゃいます", "おっしゃい"),
                                 ("なさる", "なさいます", "なさい"), ("くださる", "くださいます", "ください")):
            c = self.chains(lemma)
            self.assertEqual(c[(("polite",), "masu")].surface, masu)
            self.assertEqual(c[((), "imperative")].surface, imp)
            self.assertNotIn((("potential",), "dict"), c)
            self.assertNotIn((("passive",), "dict"), c)
