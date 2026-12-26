"""Read-only checks for the Compass filesystem view. No installation required."""
from collections import Counter
import re
import unittest

from _tools import compass_layout as nav


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = nav.catalog()
        cls.pages = nav.layout(cls.db)

    def test_clean_entry_and_access(self):
        sections = {p.name for p in nav.BROWSE.iterdir() if p.is_dir()}
        self.assertEqual(sections, {"01_Origins", "02_Studies", "03_Readers",
                                    "04_Gates", "05_Parallel"})
        nav.documents(self.pages)
        self.assertGreater(nav.check_routes(), 0)

    def test_each_reader_folder_once(self):
        roots = {p.split("/")[1] for p in self.db["files"]
                 if p.startswith(nav.READERS + "/")}
        self.assertEqual(Counter(p for names in nav.TOPICS.values() for p in names),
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

    def test_physical_studies(self):
        nav.check_storage()
        self.assertEqual(len(nav.TOPIC), 84)
        for name in nav.TOPIC:
            path = nav.HOME / nav.study(name)
            self.assertEqual(path.resolve(), path)
            self.assertTrue((path / "README.md").is_file())
            self.assertFalse((nav.HOME / name).exists())


if __name__ == "__main__":
    unittest.main()
