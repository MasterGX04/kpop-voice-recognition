"""
Tests for core/name_readings.py. The unit tests build a tiny JMnedict-style file in a tempdir (data/jmnedict/build_index.py's own
buildIndex), so they do not depend on the 25 MB real index; RealDataTests then pin the ranking against the real file when it exists.
Run with: python -m unittest core.test_name_readings
"""

import gzip
import importlib.util
import os
import shutil
import tempfile
import unittest

from core import name_readings as nr

_BUILD = os.path.join(os.path.dirname(__file__), "..", "data", "jmnedict", "build_index.py")


def _loadBuilder():
    spec = importlib.util.spec_from_file_location("jmnedict_build_index", _BUILD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry(kanji, reading, *types):
    trans = "".join(f"<name_type>{t}</name_type>" for t in types)
    return (f"<entry><k_ele><keb>{kanji}</keb></k_ele><r_ele><reb>{reading}</reb></r_ele>"
            f"<trans>{trans}<trans_det>x</trans_det></trans></entry>")


SUR, FEM, MAS, GIV, PER, UNC, PLACE = ("family or surname", "female given name or forename", "male given name or forename",
                                       "given name or forename, gender not specified", "full name of a particular person",
                                       "unclassified name", "place name")

ENTRIES = [
    _entry("名井", "みょうい", SUR), _entry("名井", "ない", SUR), _entry("名井", "みょい", SUR),
    _entry("南", "みな", FEM), _entry("南", "みなみ", FEM, SUR), _entry("南", "なみ", FEM), _entry("南", "なん", SUR),
    _entry("美奈", "みな", FEM), _entry("実奈", "みな", FEM), _entry("未奈", "みな", FEM),       # みな is a common given-name reading
    _entry("中村", "なかむら", SUR, PLACE), _entry("中村", "なかむら", SUR), _entry("中村", "おかむら", SUR),
    _entry("川", "かわ", SUR), _entry("喜多川", "きたがわ", SUR), _entry("喜多川", "きたかわ", SUR),
    _entry("祐介", "ゆうすけ", MAS),
    _entry("東京", "とうきょう", PLACE),                                                           # a place: must not be indexed
    _entry("紗夏", "さな", FEM),
]


def _xml(entries):
    return ('<?xml version="1.0"?><JMnedict>' + "".join(entries) + "</JMnedict>").encode("utf-8")


class _FixtureCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        gz = os.path.join(cls.tmp, "tiny.xml.gz")
        with gzip.open(gz, "wb") as f:
            f.write(_xml(ENTRIES))
        cls.db = os.path.join(cls.tmp, "names.sqlite")
        cls.rows = _loadBuilder().buildIndex(gz, cls.db)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)


class BuildTests(_FixtureCase):
    def test_only_person_names_are_kept_and_duplicates_merged(self):
        self.assertTrue(nr.isAvailable(self.db))
        self.assertEqual(nr.candidates("東京", "any", dbPath=self.db), [])              # a place name is not indexed
        nakamura = [c for c in nr.candidates("中村", "surname", dbPath=self.db) if c["reading"] == "なかむら"]
        self.assertEqual(len(nakamura), 1)
        self.assertEqual(nakamura[0]["n"], 2)                                            # two entries listed the same pair

    def test_missing_file_is_just_unavailable(self):
        self.assertFalse(nr.isAvailable(os.path.join(self.tmp, "nope.sqlite")))
        self.assertEqual(nr.candidates("南", "given", dbPath=os.path.join(self.tmp, "nope.sqlite")), [])


class CandidateTests(_FixtureCase):
    def test_slot_decides_between_a_surname_and_a_given_name_reading(self):
        given = nr.candidates("南", "given", dbPath=self.db)
        self.assertEqual(given[-1]["reading"], "なん")                                  # surname-only reading ranks last as a given name
        surname = nr.candidates("南", "surname", dbPath=self.db)
        self.assertEqual({c["reading"] for c in surname[:2]}, {"みなみ", "なん"})

    def test_a_common_name_reading_beats_an_equally_valid_rare_one(self):
        ranked = [c["reading"] for c in nr.candidates("南", "given", dbPath=self.db)]
        self.assertLess(ranked.index("みな"), ranked.index("なみ"))                    # みな: 4 spellings, なみ: 1

    def test_reading_made_of_the_kanjis_own_readings_beats_one_that_is_not(self):
        ranked = [c["reading"] for c in nr.candidates("中村", "surname", dbPath=self.db)]
        self.assertEqual(ranked[0], "なかむら")                                          # おかむら: 中 is never お
        self.assertGreater(nr.explainedShare("中村", "なかむら"), nr.explainedShare("中村", "おかむら"))

    def test_voiced_chunks_count_as_the_kanjis_reading(self):
        self.assertEqual(nr.explainedShare("喜多川", "きたがわ"), 1.0)                  # 川 かわ -> がわ
        self.assertEqual(nr.explainedShare("名井", "みょうい"), 1.0)                      # 名 ミョウ (on'yomi) + 井 い (kun)
        self.assertLess(nr.explainedShare("名井", "さくら"), 1.0)                        # nothing of 名井 is read さくら

    def test_tagger_agreement_and_saved_reading_move_a_candidate_up_with_a_reason(self):
        plain = nr.candidates("名井", "surname", dbPath=self.db)
        hinted = nr.candidates("名井", "surname", taggerReading="ナイ", dbPath=self.db)
        self.assertEqual(hinted[0]["reading"], "ない")
        self.assertIn("tagger agrees", hinted[0]["why"])
        saved = nr.candidates("名井", "surname", savedReading="みょい", dbPath=self.db)
        self.assertEqual((saved[0]["reading"], saved[0]["why"][-1]), ("みょい", "your saved reading"))
        self.assertNotEqual(plain[0]["reading"], "みょい")

    def test_each_candidate_says_why(self):
        top = nr.candidates("名井", "surname", dbPath=self.db)[0]
        self.assertIn("surname", top["why"])
        self.assertIn("surname", top["types"])


class SplitTests(_FixtureCase):
    def test_every_cut_is_tried_and_the_known_surname_given_cut_wins(self):
        options = nr.splits("名井南", dbPath=self.db)
        self.assertEqual((options[0]["surname"], options[0]["given"]), ("名井", "南"))
        self.assertIn("みょうい", [c["reading"] for c in options[0]["surnameCandidates"]])
        self.assertEqual(options[0]["reading"].count(" "), 1)                             # "<surname reading> <given reading>"

    def test_three_character_surname(self):
        best = nr.splits("喜多川祐介", dbPath=self.db)[0]
        self.assertEqual((best["split"], best["surname"], best["given"]), (3, "喜多川", "祐介"))
        self.assertIn("きたがわ", [c["reading"] for c in best["surnameCandidates"]])
        self.assertTrue(best["reading"].endswith(" ゆうすけ"))

    def test_the_taggers_cut_is_a_bonus(self):
        withTag = {o["split"]: o["score"] for o in nr.splits("名井南", taggerSplit=2, dbPath=self.db)}
        without = {o["split"]: o["score"] for o in nr.splits("名井南", dbPath=self.db)}
        self.assertEqual(withTag[2] - without[2], 3.0)

    def test_hints_reach_the_half_that_is_a_token(self):
        best = nr.splits("名井南", hints={"名井": "ナイ"}, dbPath=self.db)[0]
        self.assertEqual(best["surnameCandidates"][0]["reading"], "ない")

    def test_one_character_or_unknown_names(self):
        self.assertEqual(nr.splits("あ", dbPath=self.db), [])
        self.assertEqual(nr.splits("", dbPath=self.db), [])
        whole = nr.splits("紗夏", dbPath=self.db)
        self.assertIn(None, [o["split"] for o in whole])                                  # a given name on its own: "whole" option


class SearchTests(_FixtureCase):
    def test_search_by_romaji_hiragana_and_katakana(self):
        for query in ("myoui", "Myoui", "みょうい", "ミョウイ"):
            result = nr.searchByReading(query, dbPath=self.db)
            self.assertEqual(result["hiragana"], "みょうい")
            self.assertEqual([(r["kanji"], r["exact"]) for r in result["results"]], [("名井", True)])

    def test_exact_readings_first_then_longer_ones_that_start_with_it(self):
        result = nr.searchByReading("mina", dbPath=self.db)
        exact = [r["kanji"] for r in result["results"] if r["exact"]]
        self.assertEqual(set(exact), {"南", "美奈", "実奈", "未奈"})
        self.assertEqual([r["reading"] for r in result["results"] if not r["exact"]], ["みなみ"])   # 南 みなみ starts with みな
        self.assertTrue(all(r["exact"] for r in result["results"][:4]))

    def test_empty_or_unknown_query(self):
        self.assertEqual(nr.searchByReading("", dbPath=self.db)["results"], [])
        self.assertEqual(nr.searchByReading("zzzz", dbPath=self.db)["results"], [])


@unittest.skipUnless(nr.isAvailable(), "data/jmnedict/names.sqlite not built")
class RealDataTests(unittest.TestCase):
    """The eight names from the manga examples, against the real JMnedict index: the right surname | given cut is first, and the
    readings the data can settle are first. (Several readings are equally valid for a kanji, so only those that the ranking really
    decides are pinned - 南 みな, 紗夏 さな, 杏 あん stay in the list but are not guaranteed first.)"""

    def test_the_right_cut_is_first_for_all_eight(self):
        for surface, surname in [("直井怜", "直井"), ("名井南", "名井"), ("中村一葉", "中村"), ("喜多川祐介", "喜多川"),
                                 ("湊崎紗夏", "湊崎"), ("明智吾郎", "明智"), ("高巻杏", "高巻"), ("雨宮蓮", "雨宮")]:
            self.assertEqual(nr.splits(surface)[0]["surname"], surname, surface)

    def test_pinned_first_readings(self):
        for kanji, slot, reading in [("直井", "surname", "なおい"), ("中村", "surname", "なかむら"), ("喜多川", "surname", "きたがわ"),
                                     ("祐介", "given", "ゆうすけ"), ("湊崎", "surname", "みなとざき"), ("高巻", "surname", "たかまき"),
                                     ("雨宮", "surname", "あまみや")]:
            self.assertEqual(nr.candidates(kanji, slot)[0]["reading"], reading, kanji)

    def test_true_readings_are_always_in_the_list(self):
        for kanji, slot, reading in [("名井", "surname", "みょうい"), ("南", "given", "みな"), ("一葉", "given", "かずは"),
                                     ("紗夏", "given", "さな"), ("杏", "given", "あん"), ("怜", "given", "れい")]:
            self.assertIn(reading, [c["reading"] for c in nr.candidates(kanji, slot)], kanji)

    def test_reverse_search(self):
        found = [(r["kanji"], r["reading"]) for r in nr.searchByReading("myoui")["results"]]
        self.assertIn(("名井", "みょうい"), found)
        self.assertIn("紗夏", [r["kanji"] for r in nr.searchByReading("sana", limit=500)["results"]])


if __name__ == "__main__":
    unittest.main()
