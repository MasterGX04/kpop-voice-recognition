"""
Tests for core/text_store.py. Tempdir-based like core.test_vocab_store_ja, so the real DB is never touched. Run with:
    python -m unittest core.test_text_store -v
"""

import os
import shutil
import tempfile
import unittest

from core import names, text_intake, text_store, vocab_store_ja
from core.vocab_db import getConnection
from core.vocab_store_ja import READING_GROUP

SENTENCE = "夏のままで、秋をひとしずく"


def _cardRow(lemma):
    conn = getConnection()
    try:
        return conn.execute(
            """SELECT v.id, s.reading_suspended, s.cloze_suspended, s.reading_state
               FROM vocab_ja v JOIN srs_card_ja s ON s.vocab_ja_id = v.id WHERE v.lemma = ?""", (lemma,)).fetchone()
    finally:
        conn.close()


class _TempDbCase(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)


class AddSentenceTests(_TempDbCase):
    def test_new_words_become_cards_with_a_reading_occurrence(self):
        res = text_store.addSentence(SENTENCE, "Magazine Oct 2026")
        self.assertEqual(res["added"], ["夏", "侭", "秋", "一雫"])
        occs = vocab_store_ja.getOccurrences(_cardRow("夏")[0])
        self.assertEqual(len(occs), 1)
        self.assertEqual((occs[0]["group"], occs[0]["song"]), (READING_GROUP, "Magazine Oct 2026"))
        self.assertEqual(occs[0]["lyricLine"], SENTENCE)
        self.assertEqual((occs[0]["startChunk"], occs[0]["endChunk"]), (None, None))
        self.assertEqual(occs[0]["lyricId"], res["sentenceId"])

    def test_names_and_suffixes_are_not_added(self):
        res = text_store.addSentence("田中里奈さんが実例を見た", "x")
        self.assertEqual(sorted(res["added"]), sorted(["実例", "見る"]))
        self.assertIsNone(_cardRow("田中"))
        self.assertIsNone(_cardRow("さん"))

    def test_adding_twice_does_not_duplicate(self):
        text_store.addSentence(SENTENCE, "A")
        res = text_store.addSentence(SENTENCE, "A")
        self.assertEqual(res["added"], [])
        self.assertEqual(sorted(res["attached"]), sorted(["夏", "侭", "秋", "一雫"]))
        self.assertEqual(len(vocab_store_ja.getOccurrences(_cardRow("秋")[0])), 1)

    def test_default_source_when_blank(self):
        res = text_store.addSentence("秋", "  ")
        self.assertEqual(res["source"], text_store.DEFAULT_SOURCE)

    def test_new_cards_start_new_and_unsuspended(self):
        text_store.addSentence(SENTENCE, "A")
        self.assertEqual(_cardRow("夏")[1:], (0, 0, 0))


class SkipAndKnownTests(_TempDbCase):
    def test_skip_suspends_the_card_but_keeps_it_and_its_occurrence(self):
        res = text_store.addSentence(SENTENCE, "A", skip=["一雫"])
        self.assertEqual(res["skipped"], ["一雫"])
        row = _cardRow("一雫")
        self.assertEqual(row[1:3], (1, 1))
        self.assertEqual(len(vocab_store_ja.getOccurrences(row[0])), 1)
        due = {c["lemma"] for c in vocab_store_ja.getDueCards("reading", limit=50)}
        self.assertNotIn("一雫", due)
        self.assertIn("夏", due)

    def test_already_known_seeds_review_state(self):
        res = text_store.addSentence(SENTENCE, "A", alreadyKnown=["夏"])
        self.assertEqual(res["markedKnown"], ["夏"])
        self.assertEqual(_cardRow("夏")[3], 2)          # FSRS Review
        self.assertEqual(_cardRow("秋")[3], 0)

    def test_skip_does_not_touch_an_existing_card(self):
        text_store.addSentence("夏", "A")
        res = text_store.addSentence("夏と秋", "B", skip=["夏", "秋"])
        self.assertEqual(res["ignored"], ["夏"])
        self.assertEqual(res["skipped"], ["秋"])
        self.assertEqual(_cardRow("夏")[1:3], (0, 0))

    def test_skip_survives_a_rescan_of_the_same_word(self):
        text_store.addSentence(SENTENCE, "A", skip=["秋"])
        text_store.addSentence("秋が好き", "B")      # upsertVocab runs again for 秋
        self.assertEqual(_cardRow("秋")[1:3], (1, 1))


class LyricAttachTests(_TempDbCase):
    def test_lyric_added_later_attaches_to_the_same_card_and_is_shown_first(self):
        text_store.addSentence(SENTENCE, "Magazine Oct 2026")
        vocabId = _cardRow("秋")[0]
        # What core.vocab_sync does when a song lyric containing 秋 is scanned later.
        from core.kanji_reference import analyzeSelection
        lyric = "秋の風が吹く"
        entry = next(r for r in analyzeSelection(lyric, 0, len(lyric)) if r["lemma"] == "秋")
        sameId, isNew = vocab_store_ja.upsertVocab(entry)
        self.assertEqual((sameId, isNew), (vocabId, False))
        vocab_store_ja.addOccurrence(sameId, "TWICE", "Song", ["Mina"], lyric, "lyr1", 100, 140)

        occs = vocab_store_ja.getOccurrences(vocabId, limit=5)
        self.assertEqual([(o["group"], o["lyricLine"]) for o in occs], [("TWICE", lyric), (READING_GROUP, SENTENCE)])
        conn = getConnection()
        count = conn.execute("SELECT COUNT(*) FROM vocab_ja WHERE lemma = '秋'").fetchone()[0]
        conn.close()
        self.assertEqual(count, 1)

    def test_song_filter_still_returns_only_that_song(self):
        text_store.addSentence(SENTENCE, "Magazine Oct 2026")
        vocabId = _cardRow("秋")[0]
        self.assertEqual(vocab_store_ja.getOccurrences(vocabId, group="TWICE", song="Song"), [])
        self.assertEqual(len(vocab_store_ja.getOccurrences(vocabId, group=READING_GROUP, song="Magazine Oct 2026")), 1)

    def test_reading_source_shows_as_a_group_and_song(self):
        text_store.addSentence(SENTENCE, "Magazine Oct 2026")
        songs = vocab_store_ja.listSongs()
        self.assertIn((READING_GROUP, "Magazine Oct 2026"), [(s["group"], s["song"]) for s in songs])


def _name(surface, reading, note="", card=False):
    return {"surface": surface, "reading": reading, "note": note, "card": card}


class NameSaveTests(_TempDbCase):
    def test_names_are_saved_with_the_sentence_and_never_become_word_cards(self):
        res = text_store.addSentence("田中里奈さんが来た", "Manga: X", names=[_name("田中里奈", "たなか りな", "classmate")])
        self.assertEqual(res["namesSaved"], ["田中里奈"])
        self.assertEqual(res["added"], ["来る"])
        self.assertEqual(names.loadNames(), {"田中里奈": {"reading": "たなか りな", "note": "classmate", "split": None}})
        self.assertIsNone(_cardRow("田中里奈"))
        self.assertIsNone(_cardRow("田中"))

    def test_a_confirmed_name_the_tagger_shreds_does_not_become_word_cards(self):
        # 高巻杏 tokenizes as 高 / 巻 / 杏: saving it as a name in the same call keeps those pieces out of the deck
        res = text_store.addSentence("高巻杏に会った", "Manga: X", names=[_name("高巻杏", "たかまき あん")])
        self.assertEqual(res["added"], ["会う"])
        self.assertIsNone(_cardRow("巻"))

    def test_a_saved_name_is_recognised_next_time_without_being_passed_again(self):
        text_store.addSentence("ゆべしさんが来た", "A", names=[_name("ゆべし", "ゆべし")])
        parsed = text_intake.parseSentence("ゆべしさんは笑った", known={"status": {}, "kanji": set()})
        self.assertEqual([(n["surface"], n["status"]) for n in parsed["names"]], [("ゆべし", "saved")])

    def test_reading_card_for_a_name_is_optional_and_carries_the_sentence(self):
        res = text_store.addSentence("喜多川祐介が笑った", "Manga: X", names=[_name("喜多川祐介", "きたがわ ゆうすけ", "artist", card=True)])
        self.assertEqual(res["nameCards"], ["喜多川祐介"])
        row = _cardRow("喜多川祐介")
        self.assertEqual(row[1:3], (0, 0))
        conn = getConnection()
        lemmaReading, meaning, locked = conn.execute(
            "SELECT lemma_reading, meaning_json, meaning_locked FROM vocab_ja WHERE lemma = '喜多川祐介'").fetchone()
        conn.close()
        self.assertEqual(lemmaReading, "きたがわ ゆうすけ")
        self.assertIn("artist", meaning)
        self.assertEqual(locked, 1)
        occs = vocab_store_ja.getOccurrences(row[0])
        self.assertEqual((occs[0]["group"], occs[0]["lyricLine"]), (READING_GROUP, "喜多川祐介が笑った"))

    def test_no_card_unless_asked(self):
        text_store.addSentence("喜多川祐介が笑った", "Manga: X", names=[_name("喜多川祐介", "きたがわ ゆうすけ")])
        self.assertIsNone(_cardRow("喜多川祐介"))

    def test_name_card_never_overwrites_an_existing_word_card(self):
        text_store.addSentence("南", "A")                                   # the word 南 (みなみ)
        before = _cardRow("南")[0]
        res = text_store.addSentence("南さん", "B", names=[_name("南", "みな", card=True)])
        self.assertEqual(res["nameCardsSkipped"], ["南"])
        self.assertEqual(res["nameCards"], [])
        conn = getConnection()
        reading = conn.execute("SELECT lemma_reading FROM vocab_ja WHERE id = ?", (before,)).fetchone()[0]
        conn.close()
        self.assertEqual(reading, "みなみ")
        self.assertEqual(names.loadNames()["南"]["reading"], "みな")           # the name itself is still saved

    def test_incomplete_names_are_ignored(self):
        res = text_store.addSentence("秋", "A", names=[_name("", "x"), _name("南", "")])
        self.assertEqual(res["namesSaved"], [])


if __name__ == "__main__":
    unittest.main()
