"""Guard the guide against missing receipts and mixed CatOS versions."""
import hashlib
import json
from pathlib import Path
import re
import unittest

GUIDE = Path(__file__).with_name("NEO_BRIDGE.md")


class NeoGuide(unittest.TestCase):
    def test_wave_routes(self):
        seen = []
        for line in GUIDE.read_text().splitlines():
            match = re.match(r"\| (\d+[ABC]) \|", line)
            if not match:
                continue
            wave = match[1]
            seen.append(wave)
            files = {name: GUIDE.parent / path for name, path in
                     re.findall(r"\[([^\]]+)\]\(([^)]+)\)", line)}
            for path in files.values():
                self.assertTrue(path.is_file(), path)
            driver = files["Driver"].read_text()
            receipt = files["Receipt"]
            self.assertEqual(json.loads(receipt.read_bytes())["wave"], wave)
            self.assertIn(f'OUT_JSON = HERE / "{receipt.name}"', driver)
            if wave.endswith("C"):
                pairs = json.loads(files["Pairs"].read_bytes())
                digest = hashlib.sha256(files["Plan"].read_bytes()).hexdigest()
                self.assertEqual(pairs["plan_sha256"], digest)
                self.assertIn(files["Pairs"].name, driver)
                self.assertIn(files["Summary"].name, driver)
                self.assertIn(files["Plan"].name, driver)
                self.assertEqual(files["Gate"].name.split("_")[1], files["Pairs"].name.split("_")[1])
            else:
                self.assertIn(f'SRC_C = HERE / "{files["Worker"].name}"', driver)
        self.assertEqual(seen, ["56A","56B","56C","57A","57B","57C"])
