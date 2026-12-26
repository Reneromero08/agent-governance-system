"""Compass navigation checks. No model loading or writes."""
from collections import Counter
import json
from pathlib import Path
import re
import unittest
from urllib.parse import unquote

from _tools import compass_review as review


class Navigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = review.PAGE.read_text()
        text = html.split('id="catalog">', 1)[1].split('</script>', 1)[0]
        cls.index = json.loads(text)
        cls.paths = {str(Path(d) / name) for d, names in cls.index['files'].items()
                     for name in names}
        cls.gates = {r['key']:r for r in cls.index['gates']}

    def test_catalog_matches_committed_tree(self):
        self.assertEqual(review.stamp(), self.index['head'])
        expected = set(review.listing(review.stamp(), review.ROOT))
        expected.discard(review.ROOT+'/COMPASS.html')
        self.assertEqual({review.ROOT+'/'+p for p in self.paths}, expected)
        self.assertEqual({p for p in self.paths if p.lower().endswith('.md')},
                         set(self.index['titles']))
        self.assertEqual(sum(map(len, self.index['files'].values())), len(self.paths))

    def test_exact_coverage_and_no_duplicates(self):
        folders = review.study_roots(self.index['files'])
        doc = (review.HOME/'README.md').read_text()
        self.assertEqual(review.groups(doc, folders), self.index['folders'])
        with self.assertRaises(ValueError):
            review.groups(doc, folders | {'unexpected_new_branch'})
        with self.assertRaises(ValueError):
            review.groups(doc.replace('hidden_order', 'hidden_stride'), folders)

    def test_numbering_and_stops(self):
        rows = [self.gates[f'{review.MAIN}/{i:03}'] for i in range(1, 105)]
        self.assertEqual(Counter(r['state'] for r in rows),
                         {review.gate.REVIEW: 6, review.gate.STOP: 98})
        self.assertEqual(rows[33]['kind'], 'stop')
        self.assertIsNone(rows[33]['report'])
        self.assertEqual(rows[83]['report'], 'knowability_reports/maple.md')
        self.assertTrue(self.gates['compass-semiosis/007']['report'].endswith('/REPORT84.md'))
        self.assertTrue(rows[103]['source'].endswith('/register_reader.py'))
        self.assertEqual(len(self.gates), len(self.index['gates']))

    def test_review_paths(self):
        for key, row in self.gates.items():
            for k in ('report','source'):
                if row[k]:
                    self.assertIn(row[k], self.paths, key)
            for k in ('plan','evidence','result'):
                if row[k]:
                    self.assertTrue((review.gate.LAB/row[k]).is_file(), (key,k))
        for relative in ('README.md', 'ORIGINS.md', 'knowability_reports/README.md',
                         'self_expanding_compass/README.md'):
            file = review.HOME/relative
            for target in re.findall(r'\]\(([^)]+)\)',file.read_text()):
                if target.startswith(('http:', 'https:', '#')):
                    continue
                path = file.parent/unquote(target.split('#')[0])
                self.assertTrue(path.exists(), (relative,target))

    def test_historical_references_resolve_to_tracked_destinations(self):
        refs = self.index['references']
        self.assertEqual(refs['studies/phase/calibration_drift/README.md']
                         ['../blind_refinement/README.md'],
                         'studies/instruments/blind_refinement/README.md')
        for source, links in refs.items():
            self.assertIn(source, self.paths)
            for href, dest in links.items():
                path = (review.HOME / dest).resolve(strict=True)
                self.assertTrue(path.is_relative_to(review.gate.LAB), (source, href))
                self.assertTrue(path.is_file(), (source, href))

    def test_markup_in_titles_is_inert(self):
        content = ['</script><img src=x onerror=bad()>', 'signed ±1']
        encoded = review.encode(content)
        self.assertNotIn('<', encoded)
        self.assertEqual(json.loads(encoded), content)


if __name__ == '__main__':
    unittest.main()
