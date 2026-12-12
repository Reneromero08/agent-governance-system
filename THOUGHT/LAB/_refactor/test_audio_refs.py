"""Regression checks for the D02 directory split. No audio devices or builds."""
from pathlib import Path
import sqlite3
import subprocess
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import audio_refs as audio, repo_graph as graph
else:
    import audio_refs as audio
    import repo_graph as graph


class AudioTests(unittest.TestCase):
    def test_redirects_are_exact_and_scoped(self):
        mapping = audio.routes(audio.ROOT)
        self.assertEqual(len(mapping), 5)
        wave = audio.ROOT / audio.W
        operator = audio.ROOT / audio.SOURCES["operator"].parent
        old = wave / operator.name
        with audio.package_joins(mapping):
            self.assertEqual(wave / operator.name, operator)
            self.assertEqual(wave / "other" / operator.name, wave.joinpath("other", operator.name))
            self.assertEqual(wave / "unknown", wave.joinpath("unknown"))
        self.assertEqual(wave / operator.name, old)

    def test_ambiguous_or_unpinned_inputs_fail(self):
        with patch.object(Path, "exists", return_value=True), self.assertRaisesRegex(ValueError, "Ambiguous"):
            audio.routes(audio.ROOT)
        with patch.object(Path, "is_symlink", return_value=True), self.assertRaisesRegex(ValueError, "Ambiguous"):
            audio.routes(audio.ROOT)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audio.require_hash(audio.ROOT / audio.SOURCES["loop"], "0" * 64)

    def test_launcher_checks_real_inputs(self):
        command = [sys.executable, "-B", audio.__file__]
        result = subprocess.run(command + ["check"], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("12 input paths checked", result.stdout)
        for args in (["build", "loop"], ["verify", "v2"], ["self-test", "batch"]):
            self.assertEqual(subprocess.run(command + args, capture_output=True).returncode, 2)

    def test_graph_distinguishes_native_loads_and_launcher_paths(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        paths = {graph.AUDIO / file for file in audio.SOURCES.values()}
        index = graph.Graph(db, paths | {graph.AUDIO_LAUNCHER})
        for src in paths:
            index.code(src, (graph.ROOT / src).read_bytes())
        edges = db.execute("SELECT src,dst,detail FROM edges WHERE kind='audio_input'").fetchall()
        self.assertCountEqual(edges, [(str(graph.AUDIO / src), str(graph.AUDIO / dst), field)
                                      for src, field, dst in audio.bindings()])
        loop = str(graph.AUDIO / audio.SOURCES["loop"])
        self.assertIn(("requires audio_refs.py",), db.execute("SELECT reason FROM gaps WHERE src=?", (loop,)))
        self.assertFalse(db.execute("SELECT 1 FROM edges WHERE src=? AND kind='loads'", (loop,)).fetchall())

    def test_freeze_requires_matching_hash(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        freeze = graph.AUDIO / audio.R / "audio_catalytic_waveform_ising_v3/V3_FREEZE.json"
        target = graph.AUDIO / audio.SOURCES["integrated"]
        index = graph.Graph(db, {freeze, target})
        db.execute("INSERT INTO files VALUES(?,?,1,1,0)", (str(target), "stale"))
        index.audio_freeze()
        self.assertEqual(db.execute("SELECT count(*) FROM edges").fetchone(), (0,))
        db.execute("UPDATE files SET sha=?", (graph.digest(target),))
        index.audio_freeze()
        self.assertEqual(db.execute("SELECT dst,kind,basis FROM edges").fetchall(),
                         [(str(target), "frozen_input", "sha256")])


if __name__ == "__main__":
    unittest.main()
