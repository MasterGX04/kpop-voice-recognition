"""Tests for core/names.py (tempdir DB, like core.test_vocab_store_ja). Run with: python -m unittest core.test_names"""

import os
import shutil
import tempfile
import unittest

from core import names


class NamesTests(unittest.TestCase):
    def setUp(self):
        self._origCwd = os.getcwd()
        self._tmpDir = tempfile.mkdtemp()
        os.chdir(self._tmpDir)

    def tearDown(self):
        os.chdir(self._origCwd)
        shutil.rmtree(self._tmpDir, ignore_errors=True)

    def test_save_then_load(self):
        self.assertTrue(names.saveName("名井", "みょうい", "Mina's surname"))
        self.assertEqual(names.loadNames(), {"名井": {"reading": "みょうい", "note": "Mina's surname", "split": None}})

    def test_saving_again_updates_the_reading(self):
        names.saveName("南", "なん")
        self.assertFalse(names.saveName("南", "みな", "given name"))
        self.assertEqual(names.listNames(), [{"surface": "南", "reading": "みな", "note": "given name", "split": None}])

    def test_a_name_needs_surface_and_reading(self):
        for args in (("", "みな"), ("南", ""), ("  ", " ")):
            with self.assertRaises(ValueError):
                names.saveName(*args)

    def test_delete(self):
        names.saveName("ゆべし", "ゆべし")
        self.assertTrue(names.deleteName("ゆべし"))
        self.assertFalse(names.deleteName("ゆべし"))
        self.assertEqual(names.listNames(), [])

    def test_whitespace_is_trimmed(self):
        names.saveName(" 紗夏 ", " さな ")
        self.assertEqual(names.loadNames(), {"紗夏": {"reading": "さな", "note": "", "split": None}})

    def test_the_surname_given_split_is_remembered(self):
        names.saveName("名井南", "みょうい みな", split=2)
        self.assertEqual(names.loadNames()["名井南"]["split"], 2)
        names.saveName("名井南", "みょうい みな", "Mina")                 # saving again without a split clears it
        self.assertIsNone(names.loadNames()["名井南"]["split"])


if __name__ == "__main__":
    unittest.main()
