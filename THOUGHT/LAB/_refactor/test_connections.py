"""In-memory cross-project retrieval and independent numerical controls."""
import ast
import hashlib
import os
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import board, connections as c, repo_graph as graph
else:
    import board
    import connections as c
    import repo_graph as graph


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(graph.SCHEMA + c.SCHEMA)
        self.seed = c.COMPASS / "new/geometry.py"
        self.target = c.LAB / "FORMULA/active/v1/spectrum.py"

    def add(self, path, content, tracked=True):
        sha = hashlib.sha256(content.encode()).hexdigest()
        self.db.execute("INSERT INTO files(path,sha,bytes,tracked) VALUES(?,?,?,?)",
                        (str(path), sha, len(content), tracked))
        tree = ast.parse(content) if path.suffix == ".py" else None
        c.index(self.db, path, content, tree)

    def find(self, **kwargs):
        return c.discover(self.db, self.seed.relative_to(c.LAB), lambda *_: True, **kwargs)

    def test_measurement_compression_vault_bridge(self):
        self.add(self.seed, "# sensor channels\ninfo = score.T @ (p[:, None]*score)\n")
        self.add(Path("vault/Core/Geometry.md"), "projection boundary\nphase channel is absent")
        self.add(Path("vault/Core/Weak.md"), "phase loss")
        lead, = self.find(vault_slot=True)
        self.assertEqual(lead["kind"], "transfer")
        self.assertEqual(lead["source"]["lines"], {"sensor": 1, "fisher": 2})
        self.assertEqual(lead["target"]["path"], "vault/Core/Geometry.md")
        self.assertEqual(self.find(against=self.seed), [])
        self.add(Path("vault/Architecture/Older.md"), "projection boundary and phase loss")
        priority = {"vault/Core/Geometry.md": 2, "vault/Architecture/Older.md": 1}
        ranked, = self.find(vault_slot=True, importance=priority, limit=1)
        self.assertEqual(ranked["target"]["path"], "vault/Core/Geometry.md")

    def test_identifiability_requires_sensor_context(self):
        self.add(self.seed, "# identifiable response law")
        self.add(self.target, "# Fisher information and sufficient statistics")
        self.add(c.LAB / "AGENTS/x/noise.py", "# fisher test, response log")
        lead, = self.find()
        self.assertEqual(lead["kind"], "transfer")
        self.assertEqual(lead["target"]["path"], str(self.target))

    def test_clock_transfers_need_specific_evidence_on_both_sides(self):
        self.add(self.seed, "# common orbit alphabet\n# autocorrelation\n")
        self.add(self.target, "def compute_bispectrum(fft): pass")
        self.add(Path("vault/Architecture/Tools.md"), "phase recovery by triple correlation")
        self.add(Path("vault/Architecture/Weak.md"), "orbital phase, packet, FFT")
        leads = self.find(vault_slot=True, kind="transfer")
        self.assertEqual([x["target"]["path"] for x in leads],
                         [str(self.target), "vault/Architecture/Tools.md"])
        self.assertIn("codebook", leads[1]["source"]["lines"])

    def test_transfer_requires_coherent_evidence_across_projects(self):
        self.add(self.seed, "def joint(a, shift):\n    return a ^ shift\n", False)
        self.add(c.COMPASS / "other/near.py", "import fwht")
        self.add(self.target, "# unused\nfrom scipy.linalg import hadamard")
        self.add(c.LAB / "AGENTS/foo/product.py", "def hadamard(a,b): return a*b")
        self.add(c.LAB / "AGENTS/bar/other.py", "# shift")
        self.add(c.LAB / "AGENTS/B/AGENTS.md", "FWHT")
        self.add(c.LAB / "CAT_CAS/active/alt/again.py", "# walsh")
        result, = self.find()
        self.assertEqual(result["kind"], "transfer")
        self.assertEqual(result["source"]["lines"]["xor"], 2)
        self.assertIn("draft", c.display(result))
        self.assertEqual(self.find(against="FORMULA")[0]["target"]["lines"], {"walsh": 2})
        self.assertEqual(self.find(kind="copy"), [])
        with self.assertRaisesRegex(ValueError, "Stale discovery"):
            c.discover(self.db, self.seed, lambda p, _: p == self.seed)
        with self.assertRaisesRegex(ValueError, "relative path"):
            self.find(against="../AGENTS.md")

    def test_forward_and_reverse_wrappers_verify_all_hops(self):
        wrapper = c.MERA / c.OVERLAP.name
        self.add(wrapper, "# entry")
        self.add(c.OVERLAP, "# principal angles via svd")
        self.add(self.seed, "# binary pivot\nfrom math import gcd")
        self.db.execute("INSERT INTO edges VALUES(?,?,'imports','explicit',8,'')",
                        (str(wrapper), str(c.OVERLAP)))
        seen = set()
        result, = c.discover(self.db, wrapper, lambda p, _: not seen.add(p))
        self.assertEqual(seen, {wrapper, c.OVERLAP, self.seed})
        self.assertEqual(result["source"]["via"]["lines"], {"imports": 8})
        self.assertEqual(self.find(against=c.MERA)[0]["target"], result["source"])
        with self.assertRaisesRegex(ValueError, "Stale discovery"):
            c.discover(self.db, wrapper, lambda p, _: p != wrapper)

    def test_siblings_are_distinct_and_nested_files_share_a_lane(self):
        sibling = c.COMPASS / "studies/phase/hidden_timescale/Timescale.lean"
        nested = self.seed.parent / "bench/another.py"
        self.assertEqual(c.project(sibling), c.project(self.seed))
        self.assertEqual(c.experiment(nested), c.experiment(self.seed))
        self.assertNotEqual(c.experiment(sibling), c.experiment(self.seed))
        self.add(self.seed, "# unanimous neighborhoods")
        self.add(nested, "# likelihood ratio threshold")
        self.add(sibling, "-- likelihood ratio threshold")
        lead, = self.find(against=c.COMPASS)
        self.assertEqual(lead["target"]["path"], str(sibling))
        self.assertEqual(lead["kind"], "transfer")
        self.assertEqual(self.find(against=self.seed.parent), [])
        self.assertEqual(c.discover(self.db, c.COMPASS, lambda *_: True), [])

    def test_vault_lead_shares_budget_and_respects_scope(self):
        self.add(self.seed, "# shift joint xor")
        self.add(self.target, "# walsh")
        self.add(Path("vault/Core/Idea.md"), "# walsh", False)
        self.add(Path("vault/Architecture/Other.md"), "# walsh", False)
        pair = self.find(vault_slot=True, limit=2)
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[0]["target"]["path"], str(self.target))
        self.assertIn("(vault)", c.display(pair[1]))
        self.assertEqual(self.find(vault_slot=True, limit=1), pair[:1])
        self.assertEqual(self.find(vault_slot=True, against="FORMULA"), pair[:1])
        self.assertTrue(self.find(vault_slot=True, against="vault"))

    def test_review_is_symmetric_and_expires_on_new_content(self):
        self.add(self.seed, "# joint shift xor")
        self.add(self.target, "# walsh")
        versions = frozenset(self.db.execute("SELECT path,sha FROM files"))
        self.assertEqual(self.find(reviewed={versions}), [])
        self.assertEqual(c.discover(self.db, self.target, lambda *_: True, reviewed={versions}), [])
        self.assertEqual(len(self.find()), 1)
        self.db.execute("UPDATE files SET sha='new' WHERE path=?", (str(self.seed),))
        self.assertEqual(len(self.find(reviewed={versions})), 1)

    def test_repeated_driver_is_one_suggestion(self):
        body = "def go():\n" + "".join(f"    x = {i}\n" for i in range(20))
        self.add(self.seed, body)
        for i in range(4):
            self.add(c.COMPASS / f"experiment_{i}/verify.py", f"# {i}\n" + body)
        self.assertEqual(len(self.find(kind="reuse")), 1)

    def test_output_text_cannot_complete_a_transfer(self):
        self.add(self.seed, 'x = np.roll(a ^ b, 1)\nprint(\n    "Joint C1&C2 pass"\n)\n')
        self.add(self.target, "import fwht")
        self.assertFalse(self.find(kind="transfer"))
        terms = dict(self.db.execute("SELECT name,line FROM signals WHERE path=?", (str(self.seed),)))
        self.assertEqual(terms, {"xor": 1, "shift": 1})

    def test_studies_are_visible_but_graph_maintenance_is_excluded(self):
        self.add(self.seed, "def joint(a, shift): return a ^ shift")
        folder = c.LAB / "_refactor"
        self.add(folder / "decision_memory.py", "import fwht")
        self.add(folder / "connections.py", "import fwht")
        self.add(folder / "test_connections.py", "import fwht")
        lead, = self.find(against=folder)
        self.assertEqual(lead["target"]["path"], str(folder / "decision_memory.py"))
        self.assertTrue(c.eligible(folder / "HANDOFF.md"))
        self.assertFalse(c.eligible(c.LAB / "archive/_refactor/HANDOFF.md"))
        self.assertTrue(all((graph.ROOT / path).is_file() for path in c.STUDY_FILES))

    def test_reuse_preserves_all_matches_and_expires_both_directions(self):
        body = "def geometry():\n" + "".join(f"    x = {i}\n" for i in range(20))
        self.add(self.seed, body)
        for i in range(3):
            self.add(self.target.with_name(f"version{i}.py"), f"# {i}\n" + body)
        self.add(self.target.with_name("different.py"), body.replace("x = 10", "x = 77"))
        self.add(self.seed.with_name("sibling.py"), body)
        c.link_functions(self.db)
        match, = self.find(kind="reuse")
        self.assertIn("geometry@1", c.display(match))
        rows = self.db.execute("SELECT dst,kind,basis,line,detail FROM edges WHERE src=?",
                               (str(self.seed),)).fetchall()
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row[1:], ("reuse", "ast", 1, "geometry"))
        self.db.execute("DELETE FROM signals WHERE path=?", (str(self.seed),))
        c.link_functions(self.db)
        self.assertFalse(self.db.execute("SELECT 1 FROM edges WHERE src=? OR dst=?",
                                        (str(self.seed),) * 2).fetchall())

    def test_copy_and_function_sharing_are_distinct_and_bounded(self):
        body = "def f():\n" + "".join(f"    x = {i}\n" for i in range(50))
        self.add(self.seed, body)
        self.add(self.target, body)
        self.add(Path("CAPABILITY/PRIMITIVES/helper.py"), "# other globals\n" + body)
        self.assertEqual([r["kind"] for r in self.find()], ["copy", "reuse"])
        self.assertEqual(len(self.find(limit=1)), 1)
        self.assertFalse(self.db.execute("SELECT 1 FROM edges").fetchall())

    def test_duplicated_files_and_main_stay_in_discovery_only(self):
        body = "def main():\n" + "".join(f"    x = {i}\n" for i in range(50))
        self.add(self.seed, body)
        self.add(self.target, "# wrapper\n" + body)
        self.add(self.seed.with_name("same.py"), body.replace("main", "solve"))
        self.add(self.target.with_name("same.py"), body.replace("main", "solve"))
        c.link_functions(self.db)
        self.assertEqual(len(self.find(kind="reuse")), 1)
        self.assertFalse(self.db.execute("SELECT 1 FROM edges").fetchall())

    def test_related_is_a_hypothesis_without_a_known_rule(self):
        self.add(self.seed, "# circulant low rank")
        self.add(self.target, "# toeplitz truncated_svd")
        result, = self.find()
        self.assertEqual(result["kind"], "related")
        self.assertIn("assumptions", result["check"])

    @patch.object(board, "read", return_value="")
    def test_impact_keeps_examples_compact_without_index(self, _read):
        with patch.dict(os.environ, {"AGS_DISCOVERY_GRAPH": ""}), patch.object(graph, "regular", return_value=True):
            self.assertFalse(list(graph.impact_hints([self.seed])))
            notes = list(graph.impact_hints(p for p, *_ in c.WORKED))
            self.assertEqual(len(notes), 2)
            self.assertIn("fault", notes[0])
            self.assertIn("joint", notes[1])
            self.assertEqual(list(c.hints([c.WALSH], lambda p: p == c.WALSH)), [])

    def test_older_graph_explains_rebuild(self):
        empty = sqlite3.connect(":memory:")
        self.addCleanup(empty.close)
        with self.assertRaisesRegex(ValueError, "Rebuild"):
            c.discover(empty, self.seed, lambda *_: True)


class BoardTests(unittest.TestCase):
    SAMPLE = """# Lab
## 2026-12-12 | GEOM-01 - Pairs
**For** `task_equivalence` and `fault_depth`
Test the pair score.
## 2026-12-12 | SEED-01 - Purchase
**For** `buying_stability`
Check both purchases.
## 2026-12-11 | Original note
Original text.
"""

    def test_headlines_keep_legacy_posts_and_isolate_details(self):
        posts = list(board.posts(self.SAMPLE))
        self.assertEqual([tag for tag, *_ in posts], ["GEOM-01", "SEED-01", None])
        self.assertIn("Test the pair", posts[0][3])
        self.assertNotIn("Check both purchases", posts[0][3])
        self.assertEqual(posts[0][2], {"task_equivalence", "fault_depth"})

    def test_impact_limits_to_one_relevant_headline(self):
        seed = c.COMPASS / "studies/inquiry/buying_stability/experiment.py"
        with patch.object(board, "read", return_value=self.SAMPLE):
            self.assertIn("SEED-01", board.hint([seed]))
            self.assertIsNone(board.hint([c.COMPASS / "buying_stability_copy/x.py"]))
            lines = list(graph.impact_hints([seed, c.COMPASS / "studies/cooperation/fault_depth/inspection.py"]))
            self.assertEqual(sum(line.startswith("Lab board") for line in lines), 1)
        with patch.object(board, "read", side_effect=FileNotFoundError):
            self.assertIsNone(board.hint([seed]))

    def test_routing_and_specificity(self):
        text = "## 2026-12-12 | ALL-01 - Project\n**For** `CAT_CAS`\n" + self.SAMPLE
        with patch.object(board, "read", return_value=text):
            self.assertIn("SEED-01", board.hint([c.COMPASS / "studies/inquiry/buying_stability/experiment.py"]))
        broken = text + "## 2026-12-13 | ALL-01 - Missing\n"
        errors = list(board.problems(broken, {"CAT_CAS", "task_equivalence", "buying_stability"}))
        for expected in ("Missing post ID", "Duplicate", "needs one", "unknown folder fault_depth"):
            self.assertTrue(any(expected in s for s in errors))

    def test_board_has_valid_routes(self):
        text = board.read()
        self.assertEqual(board.check_routes(text), [])
        routes = {tag: lanes for tag, _, lanes, _ in board.posts(text)}
        self.assertIn("anonymous_memory", routes["MEM-01"])
        if "CAL-01" in routes:
            self.assertIn("live_small_wall", routes["CAL-01"])

    def test_separate_handoff_card_and_reply(self):
        card_text = (
            "## 2026-12-13 | FRONTA-01 · Fresh evidence\n"
            "**For** `task_equivalence`\n**From** A\n**To** B\n**State** Request\n"
        )
        reply = (
            "## 2026-12-13 | FRONTB-02 · Result\n"
            "**For** `task_equivalence`\n**From** B\n**To** A\n**State** Done\n"
            "**Reply to** FRONTA-01\n"
        )
        self.assertEqual(board.card("FRONTA-01.md", card_text), card_text.strip())
        combined = board.merge(self.SAMPLE, [reply, card_text])
        self.assertEqual(board.thread(combined, "FRONTA-01"), [reply.strip()])
        self.assertEqual(list(board.check_threads(combined)), [])
        self.assertIn("missing post", next(board.check_threads(reply)))
        recursive = card_text + "**Reply to** FRONTB-02\n"
        self.assertIn("circular reply", next(board.check_threads(recursive + reply)))
        with self.assertRaisesRegex(ValueError, "matching ID"):
            board.card("FRONTB-02.md", card_text)
        with self.assertRaisesRegex(ValueError, "valid"):
            board.card("FRONTB-02.md", reply.replace("FRONTA-01", "not an ID"))
        with self.assertRaisesRegex(ValueError, "State"):
            board.card("FRONTB-02.md", reply.replace("**State** Done\n", ""))

    def test_since_includes_local_cards_and_skips_committed_card(self):
        import io
        head = "## 2026-12-13 | FRONTA-01 · Frozen card\n**For** `task_equivalence`\n"
        local = "## 2026-12-13 | FRONTB-02 · Local reply\n**For** `task_equivalence`\n"
        with patch.object(board, "markdown_mode", return_value=False), \
                patch.object(board, "read", return_value=board.merge(self.SAMPLE, [local, head])), \
                patch.object(board, "previous_cards", return_value=[head]), \
                patch.object(board.subprocess, "run", return_value=unittest.mock.Mock(returncode=0, stdout=self.SAMPLE)), \
                patch("sys.argv", ["board.py", "--since", "abcdef0", "--lane", "task_equivalence"]), \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            board.main()
        self.assertEqual(out.getvalue().strip(), local.splitlines()[0][3:])

    def test_since_includes_replies_and_ignores_unchanged_posts(self):
        import io
        changed = self.SAMPLE.replace("Test the pair score.", "Test the pair score.\nReply with evidence.")
        with patch.object(board, "markdown_mode", return_value=False), \
                patch.object(board, "read", return_value=changed), \
                patch.object(board, "previous_cards", return_value=[]), \
                patch.object(board.subprocess, "run", return_value=unittest.mock.Mock(returncode=0, stdout=self.SAMPLE)), \
                patch("sys.argv", ["board.py", "--since", "abcdef0"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            board.main()
            self.assertEqual(out.getvalue().strip(), "2026-12-12 | GEOM-01 - Pairs")
        with self.assertRaises(ValueError):
            board.previous("HEAD:other-file")


class TransferTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy required for the numerical probes")
        if __package__:
            from . import connection_checks as checks
        else:
            import connection_checks as checks
        self.np, self.checks = np, checks

    def test_placement_groups_on_pinned_calibration(self):
        result = self.checks.placements()
        self.assertEqual((result["blocks"], result["peak"], result["placements"]), (15, 6, 105))
        self.assertEqual(result["by_score"], {2: 56, 3: 28, 4: 14, 5: 7})
        self.assertEqual(result["by_anchor_sum"], {4: 28, 5: 32, 6: 22, 7: 16, 8: 5, 9: 2})

    def test_purchases_negative_control(self):
        self.assertEqual(self.checks.purchases(), dict(loss_pairs=28, independent=[12, 64], reused=[0, 8]))

    def test_recorded_policy_and_unseen_pair_labels(self):
        result = self.checks.fault()
        self.assertEqual((result["pairs"], result["strongest"]), (465, 15))
        self.assertEqual(result["lower_participation"], [(-8, 0), (0, 8)])
        self.assertEqual((result["exact_answers"], result["leaves"], result["unsafe"]), (121086, 344, 0))
        self.assertGreater(result["rank16_energy"], 0.95)
        self.assertGreater(result["rank16_unsafe"], 0)

    def test_walsh_prediction_against_direct_enumeration(self):
        from _lib.invariants import walsh
        np = self.np
        for n in (1, 2, 8, 16):
            words = np.random.default_rng(n).integers(0, 2, (2, 4, 2, n))
            bins, spectrum = self.checks.joint_counts(words)
            for shift in range(n):
                for pop in range(2):
                    u, v = words[pop, :, 0], words[pop, :, 1]
                    hits = (u + 2 * v[:, np.arange(n) ^ shift]).ravel()
                    np.testing.assert_array_equal(bins[shift, pop], np.bincount(hits, minlength=4))
            np.testing.assert_array_equal(walsh(spectrum), n * (bins[:, 0, 3] - bins[:, 1, 3]))
        with self.assertRaises(ValueError):
            walsh([1, 2, 3])

    def test_joint_counts_require_xor_shifts_and_exact_counts(self):
        np = self.np
        words = np.zeros((2, 1, 2, 4), dtype=np.uint64)
        words[0, 0, 0, 1] = 1
        words[0, 0, 1, 2] = 1
        words[1, 0, 0, :3] = 1
        words[1, 0, 1] = 1
        bins, _ = self.checks.joint_counts(words)
        # A cyclic offset of one aligns the two singletons. XOR needs three.
        u, v = words[0, 0]
        self.assertEqual(np.roll(u, 1) @ v, 1)
        np.testing.assert_array_equal(bins[1, 0], [2, 1, 1, 0])
        np.testing.assert_array_equal(bins[3, 0], [3, 0, 0, 1])
        # In characteristic three the distinct joint counts collapse.
        np.testing.assert_array_equal(bins[1, :, 3], [0, 3])
        np.testing.assert_array_equal(bins[1, :, 3] % 3, [0, 0])

    def test_unsigned_marginals_and_population_contract(self):
        from _lib.invariants import xor_joint_counts
        np = self.np
        for dtype in (np.uint64, np.uint8, np.bool_, np.int32):
            words = np.ones((3, 1, 2, 4), dtype=dtype)
            bins, spectra = xor_joint_counts(words)
            self.assertEqual(bins.dtype, np.int64)
            np.testing.assert_array_equal(bins, np.tile([0, 0, 0, 4], (4, 3, 1)))
            np.testing.assert_array_equal(spectra, np.tile([16, 0, 0, 0], (3, 1)))
            with self.assertRaisesRegex(ValueError, "two parity"):
                self.checks.joint_counts(words)
        for shape in ((2, 1, 2), (2, 1, 3, 4), (2, 0, 2, 4), (2, 1, 2, 3)):
            with self.assertRaises(ValueError):
                xor_joint_counts(np.zeros(shape, dtype=int))
        for value in (1.0, -1, 2, np.uint64(2**63)):
            with self.assertRaisesRegex(ValueError, "binary"):
                xor_joint_counts(np.full((2, 1, 2, 4), value))

    def test_anonymous_partitions_recover_all_five_levels(self):
        p = self.np.arange(31)
        levels = self.np.gcd(64, self.np.r_[p, p + 32] - p[:, None])
        result = self.checks.relabel_control(levels)
        self.assertEqual(result["comparisons"], 29760)
        self.assertEqual(result["pairs_by_score"], {2: 240, 3: 120, 4: 60, 5: 30, 6: 15})
        self.assertEqual(result["disrupted"], 64)
