"""Read-only checks for the Compass filesystem view. No installation required."""
from collections import Counter
from pathlib import Path
import re
import unittest

from _tools import compass_layout as nav


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = nav.catalog()
        cls.pages, cls.links, cls.mask = nav.layout(cls.db)

    def test_clean_entry_and_access(self):
        sections = {p.name for p in nav.BROWSE.iterdir() if p.is_dir()}
        self.assertEqual(sections, {"01_Origins", "02_Studies", "03_Readers",
                                    "04_Gates", "05_Parallel"})
        nav.documents(self.pages)
        self.assertGreater(nav.check_routes(self.mask), 0)
        self.assertTrue(sections.isdisjoint(self.mask.splitlines()))
        with self.assertRaisesRegex(ValueError, "No route"):
            nav.check_routes(self.mask + "unreachable\n")

    def test_each_reader_folder_once(self):
        roots = {p.split("/")[1] for p in self.db["files"]
                 if p.startswith(nav.READERS + "/")}
        reader = nav.HOME / nav.READERS
        self.assertEqual(Counter(p.name for p in self.links.values() if p.parent == reader),
                         Counter(roots))
        with self.assertRaises(ValueError):
            nav.coverage(roots, [*roots, "sessions"], "topics")
        with self.assertRaises(ValueError):
            nav.coverage(roots | {"fresh"}, roots, "topics")

    def test_offline_chapters_match_filesystem(self):
        self.assertEqual(list(self.db["readerTopics"].values()), list(nav.TOPICS.values()))
        for path in self.pages:
            self.assertIn(str(path.relative_to(nav.HOME)), self.db["titles"])

    def test_numbered_list_preserves_all_decisions(self):
        rows = [line for path, text in self.pages.items() if path.parent.name == "04_Gates"
                for line in text.splitlines() if re.match(r"\| \d{3} \|", line)]
        self.assertEqual([int(row.split("|")[1]) for row in rows], list(range(1, 105)))
        self.assertEqual(sum("[Review]" in row for row in rows), 6)
        self.assertIn("034.stop.json", rows[33])
        self.assertNotIn("[Evidence]", rows[33])
        self.assertIn("register_gate.json", rows[103])

    def test_shortcuts_optional_and_internal(self):
        for alias, target in self.links.items():
            self.assertTrue(alias.is_relative_to(nav.BROWSE))
            self.assertTrue(target.is_relative_to(nav.HOME))
            self.assertFalse(target.is_relative_to(nav.BROWSE))
            self.assertTrue(target.exists())
            if alias.is_symlink():
                self.assertFalse(Path(alias.readlink()).is_absolute())
                self.assertTrue(alias.samefile(target))
        if (nav.HOME / ".hidden").exists():
            nav.local(self.links, self.mask)
            wrong = dict(self.links)
            wrong[next(iter(wrong))] = nav.HOME / "README.md"
            with self.assertRaisesRegex(ValueError, "Unexpected shortcut"):
                nav.local(wrong, self.mask)


if __name__ == "__main__":
    unittest.main()
