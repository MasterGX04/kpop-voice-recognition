"""Tests for GroupRegistry.getGroupMediaDir(): a relative media folder must resolve against the app, never the current
directory. Run with: python -m unittest core.test_group_media_dir -v"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from core.group_registry import GroupRegistry, getAppRoot


def _registry(iconsRoot: Path) -> GroupRegistry:
    # Built without __init__, which would scan and rewrite the real groups.json; only the lookup is under test.
    reg = GroupRegistry.__new__(GroupRegistry)
    reg.iconsRoot = iconsRoot
    reg.groups = {}
    return reg


class MediaDirTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reg = _registry(Path(self.tmp.name))
        self.startCwd = os.getcwd()
        self.addCleanup(os.chdir, self.startCwd)

    def test_default_is_absolute_and_under_the_app_root(self):
        path = self.reg.getGroupMediaDir("BTS")
        self.assertTrue(os.path.isabs(path), path)
        self.assertEqual(Path(path), getAppRoot() / "training_data" / "BTS")

    def test_result_does_not_depend_on_the_current_directory(self):
        here = self.reg.getGroupMediaDir("BTS")
        os.chdir(self.tmp.name)
        self.assertEqual(self.reg.getGroupMediaDir("BTS"), here)

    def test_a_relative_saved_folder_resolves_against_the_app_root(self):
        group = Path(self.tmp.name) / "TWICE"
        group.mkdir()
        (group / "group.json").write_text(json.dumps({"members": [], "mediaDir": "music\\TWICE"}), encoding="utf-8")
        os.chdir(self.tmp.name)
        path = self.reg.getGroupMediaDir("TWICE")
        self.assertTrue(os.path.isabs(path), path)
        self.assertEqual(Path(path), getAppRoot() / "music\\TWICE")

    def test_an_absolute_saved_folder_is_kept_exactly(self):
        group = Path(self.tmp.name) / "ITZY"
        group.mkdir()
        absolute = str(Path(self.tmp.name) / "somewhere" / "ITZY")
        (group / "group.json").write_text(json.dumps({"members": [], "mediaDir": absolute}), encoding="utf-8")
        self.assertEqual(self.reg.getGroupMediaDir("ITZY"), absolute)


if __name__ == "__main__":
    unittest.main()
