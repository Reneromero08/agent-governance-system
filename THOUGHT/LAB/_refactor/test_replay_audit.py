"""Offline regression checks for replay coverage. All mutations are in memory."""
from contextlib import redirect_stdout
import ast
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import replay_audit as replay
else:
    import replay_audit as replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.case = replay.CASES["spectral_150_160"]
        self.entry = self.case.entry
        self.home = self.entry.parent
        self.record = self.home / "results.json"
        self.inner = self.home / "matches.json"
        self.helper = self.home.parent / "shared.py"
        self.g = replay.Dependencies()
        for p in (self.entry, self.record, self.inner, self.helper, self.home / "ambiguity.py",
                  self.home / "ambiguity.json"):
            self.g.sha[p] = hashlib.sha256(str(p).encode()).hexdigest()
        self.g.edge(self.entry, self.helper, "imports")
        self.g.edge(self.helper, self.entry, "loads")
        self.g.edge(self.record, self.inner, "hash_ref")
        self.g.edge(self.inner, self.entry, "hash_ref")
        self.saved = replay.snapshot(self.g, self.case)

    def test_original_and_supplemental_pins_stay_separate(self):
        self.assertEqual(set(self.saved["recorded"]), {str(self.entry)})
        self.assertEqual(set(self.saved["supplemental"]), {str(self.helper)})
        self.g.edge(self.inner, self.helper, "replay_pin")
        self.assertEqual(self.saved, replay.snapshot(self.g, self.case))
        self.g.edge(self.inner, self.helper, "hash_ref")
        self.assertTrue(list(replay.changes(self.g, self.case, self.saved)))

    def test_changed_script_and_changed_record_both_fail(self):
        for path in (self.entry, self.helper, self.record, self.inner):
            with patch.dict(self.g.sha, {path: "f" * 64}):
                errors = list(replay.changes(self.g, self.case, self.saved))
                self.assertIn(f"changed: {path}", errors)

    def test_receipt_diagnostics_require_exact_fields_and_preserved_bytes(self):
        old = b'{"receipt":{"receipt_hash":"' + b'a'*64 + b'"},"measurement":0.10000000000000001}'
        new = old.replace(b'a'*64, b'b'*64)
        self.assertEqual(replay.receipt_fields(old, new), ["receipt.receipt_hash"])
        for other in (new.replace(b'0001}', b'0002}'), new.replace(b'measurement', b'value'),
                      new.replace(b'b'*64, b'bad'), new + b'\n'):
            self.assertFalse(replay.receipt_fields(old, other))
        self.assertFalse(replay.receipt_fields(old.replace(b'"receipt"', b'"data"'),
                                               new.replace(b'"receipt"', b'"data"')))
        with self.assertRaises(ValueError):
            replay.receipt_fields(old, b'{"x":1,"x":2}')

    def test_explained_receipt_change_still_fails(self):
        self.g.sha[self.record] = "f"*64
        with patch.object(replay, "evidence_difference", return_value="receipt hashes only"), \
                patch.object(replay, "read_manifest", return_value=self.saved), \
                redirect_stdout(io.StringIO()) as output:
            self.assertFalse(replay.audit(self.g, ["spectral_150_160"], mode="current"))
        self.assertIn(f"changed: {self.record} · receipt hashes only", output.getvalue())

    def test_missing_dependency_cannot_disappear_from_audit_or_reruns(self):
        del self.g.sha[self.helper]
        self.g.code.clear()
        self.g.reverse.clear()
        errors = list(replay.changes(self.g, self.case, self.saved))
        self.assertIn(f"missing: {self.helper}", errors)
        group, = [
            g for g in replay.effects(self.g, [self.helper], {"spectral_150_160": self.saved}) if g["case"]]
        self.assertEqual(group["commands"], list(self.case.checks))

    def test_added_and_unresolved_dependencies_fail(self):
        extra = self.home / "extra.py"
        self.g.sha[extra] = "a" * 64
        self.g.edge(self.helper, extra, "imports")
        self.assertIn(f"new supplemental: {extra}", list(replay.changes(self.g, self.case, self.saved)))
        self.g.gaps[extra].add("computed loader")
        with self.assertRaisesRegex(ValueError, "computed loader"):
            replay.snapshot(self.g, self.case)

    def test_separate_numerical_driver_closure_is_checked(self):
        driver = self.home / "numeric.py"
        dep = self.home / "support.py"
        self.g.sha.update({driver: "a" * 64, dep: "b" * 64})
        self.g.edge(driver, dep, "imports")
        self.g.edge(self.record, driver, "hash_ref")
        case = replay.Case(self.entry, self.case.revision, self.case.records, (), drivers=(driver.name,))
        saved = replay.snapshot(self.g, case)
        self.assertIn(str(driver), saved["recorded"])
        self.assertIn(str(dep), saved["supplemental"])
        del self.g.sha[dep]
        with self.assertRaisesRegex(ValueError, "Missing inputs"):
            replay.snapshot(self.g, case)

    def test_frozen_proofs_and_upstream_results_select_checks_even_without_live_edges(self):
        names = ("radical_readout", "selective_resolution", "coherent_substitution",
                 "intervention_calibration", "shared_world", "new_measurements", "commitment_distance")
        saved = {n: replay.read_manifest(n) for n in names}
        for name in names:
            case = replay.CASES[name]
            if name == "coherent_substitution":
                continue
            lean, = [p for p in replay.frozen_files(saved[name])
                     if p.suffix == ".lean" and p.parent == case.entry.parent]
            group, = replay.effects(self.g, [lean], {name: saved[name]})
            self.assertEqual(group["case"], name)
            self.assertIn("python3 -B verify.py" + ("" if name == "commitment_distance" else " --check"),
                          group["commands"])
            self.assertTrue(any(case.alternative.stem in cmd for cmd in group["commands"]))
            self.assertNotIn(case.alternative, replay.frozen_files(saved[name]))
        start = replay.COMPASS / "selective_resolution/results.json"
        groups = replay.effects(self.g, [start], saved)
        self.assertEqual({group["case"] for group in groups}, set(names[1:6]))
        self.assertTrue(all(group["commands"] for group in groups))

    def scan_files(self, data):
        inventory = b"\0".join(str(p).encode() for p in data)
        with patch.object(replay.graph, "git", return_value=inventory), \
             patch.object(replay.graph, "regular", return_value=True), \
             patch.object(Path, "read_bytes", lambda p: data[p.relative_to(replay.graph.ROOT)]), \
             patch.object(replay.graph, "digest", lambda p: hashlib.sha256(data[p]).hexdigest()), \
             patch.object(Path, "stat") as stat:
            stat.return_value.st_size = 42
            return replay.live()

    def test_composed_proof_finds_only_its_local_checker_even_after_source_drift(self):
        source = self.home / "First.lean"
        other = self.home.parent / "combined"
        verify = other / "verify.py"
        receipt = other / "verification.json"
        data = {replay.LAB / source: b"-- changed", replay.LAB / verify:
                b'"""Standalone\nREPRO: python3 -B verify.py --check\n"""',
                replay.LAB / receipt: json.dumps(dict(status="lean_kernel_verified", sources={
                    "verify.py": "a"*64, f"../{self.home.name}/First.lean": "b"*64})).encode()}
        graph = self.scan_files(data)
        groups = {g["directory"]: g for g in replay.effects(graph, [source], {})}
        self.assertEqual(groups[str(other)]["commands"], ["python3 -B verify.py --check"])
        self.assertFalse(graph.records[receipt])

    def test_named_checker_follows_its_own_receipt_and_previous_stage_after_drift(self):
        verify = self.home / "verify_pulse.py"
        other = self.home / "verify_other.py"
        receipt = self.home / "pulse_verification.json"
        prior = self.home / "sweep_verification.json"
        proof = self.home / "Pulse.lean"
        sources = {file.name: "a" * 64 for file in (proof, verify, prior)}
        data = {replay.LAB / proof: b"-- edited",
                replay.LAB / verify: b'"""Check\nREPRO: python3 -B verify_pulse.py --check\n"""',
                replay.LAB / other: b'"""Other\nREPRO: python3 -B verify_other.py --check\n"""',
                replay.LAB / prior: b"{}",
                replay.LAB / receipt: json.dumps(dict(status="lean_kernel_verified", sources=sources)).encode()}
        graph = self.scan_files(data)
        for target in (proof, prior):
            group, = replay.effects(graph, [target], {})
            self.assertEqual(group["commands"], ["python3 -B verify_pulse.py --check"])
            self.assertEqual(group["tests"], ["verify_pulse.py"])
        self.assertFalse(graph.records[receipt])

    def test_saved_proof_chain_selects_all_three_replays_when_live_links_are_lost(self):
        names = ("blind_refinement", "calibration_drift", "moving_reference")
        saved = {name: replay.read_manifest(name) for name in names}
        home = replay.COMPASS / "blind_refinement"
        for proof in ("Sweep.lean", "Pulse.lean"):
            groups = {g["case"]: g["commands"] for g in replay.effects(self.g, [home / proof], saved)}
            self.assertEqual(set(groups), set(names))
            for name, commands in groups.items():
                self.assertIn("python3 -B verify.py --check", commands)
                self.assertTrue(any(f"audit_compass_proofs {name})" in cmd for cmd in commands))
            for stage in ("sweep", "pulse"):
                self.assertIn(f"python3 -B verify_{stage}.py --check", groups["blind_refinement"])
        formalgen = Path("FORMALGEN/formalgen/__init__.py")
        self.assertIn(str(formalgen), saved["moving_reference"]["supplemental"])

    def test_downstream_record_offers_only_its_documented_local_scripts(self):
        folder = self.home.parent / "later"
        receipt = folder / "followup.json"
        local = folder / "audit.py"
        self.g.edge(receipt, self.record, "hash_ref")
        self.g.edge(receipt, local, "hash_ref")
        self.g.edge(receipt, self.helper, "hash_ref")
        for p in (local, self.helper, folder / "other.py"):
            self.g.instructions[p].append(f"python3 -B {p.name} --check")
        group, = [g for g in replay.effects(self.g, [self.record], {})
                  if g["directory"] == str(folder)]
        self.assertEqual(group["commands"], ["python3 -B audit.py --check"])
        self.assertEqual(group["affected"], ["followup.json"])
        self.assertIsNone(group["case"])

    def test_reverse_impact_includes_tests_but_not_unrelated_experiments(self):
        test = self.home / "test_panel.py"
        self.g.edge(test, self.entry, "imports")
        self.g.edge(self.home.parent / "other/test_other.py", self.home.parent / "other/x.py", "imports")
        groups = replay.effects(self.g, [self.helper], {"spectral_150_160": self.saved})
        self.assertEqual({g["directory"] for g in groups}, {str(self.home), str(self.home.parent)})
        selected, = [g for g in groups if g["case"]]
        self.assertEqual(selected["tests"], [test.name])
        self.assertIn(self.record.name, selected["affected"])
        self.assertEqual(replay.effects(self.g, [self.home.parent / "other/x.py"],
                                        {"spectral_150_160": self.saved})[0]["commands"], [])

    def test_command_discovery_allows_only_simple_checks(self):
        text = """    python3 -B a.py match --check
python3 -B a.py score --check
python3 -B a.py --write
python3 -B b.py --check && touch f
python3 -B ../other.py --check"""
        self.assertEqual(list(replay.replay_commands(text)), [
            ("a.py", "python3 -B a.py match --check"), ("a.py", "python3 -B a.py score --check")])

    def test_shared_replay_selects_historical_parity_without_rewriting_evidence(self):
        library = Path("CAT_CAS/_lib/compass_measurements.py")
        names = ("partial_trust", "online_map", "adaptive_memory", "rule_recall")
        saved = {name: replay.read_manifest(name) for name in names}
        for name, manifest in saved.items():
            case = replay.CASES[name]
            self.assertNotIn(case.alternative, replay.frozen_files(manifest))
            self.assertNotIn(library, replay.frozen_files(manifest))
            self.g.edge(case.alternative, library, "imports")
        groups = {g["case"]: g for g in replay.effects(self.g, [library], saved)}
        self.assertEqual(groups.keys(), saved.keys())
        for name, group in groups.items():
            case = replay.CASES[name]
            self.assertEqual(group["directory"], str(case.entry.parent))
            self.assertEqual(group["commands"], list(case.checks))
            self.assertTrue(any(case.alternative.stem in cmd for cmd in group["commands"]))
        online = replay.CASES["online_map"]
        group, = replay.effects(self.g, [online.alternative], saved)
        self.assertEqual(group["case"], "online_map")

    def test_generation_parity_selected_once_outside_frozen_evidence(self):
        library = Path("CAT_CAS/_lib/compass_generation.py")
        self.g.edge(replay.GENERATION_CHECK, library, "imports")
        group, = replay.effects(self.g, [library], {"spectral_150_160": self.saved})
        self.assertEqual(group["directory"], "CAT_CAS/tools")
        self.assertEqual(group["commands"], [
            "(cd ../.. && python3 -B -m CAT_CAS.tools.check_compass_generation)"])
        self.assertIsNone(group["case"])

    def test_query_audit_selects_both_experiments_without_changing_their_pins(self):
        names = ("challenge_memory", "timing_inquiry")
        saved = {name: replay.read_manifest(name) for name in names}
        entry = replay.CASES[names[0]].alternative
        core = Path("CAT_CAS/_lib/compass_query_audit.py")
        self.g.edge(entry, core, "imports")
        groups = replay.effects(self.g, [core], saved)
        self.assertEqual({group["case"] for group in groups}, set(names))
        for group in groups:
            name = group["case"]
            self.assertEqual(replay.CASES[name].alternative, entry)
            self.assertTrue({entry, core}.isdisjoint(replay.frozen_files(saved[name])))
            self.assertTrue(any(f"audit_compass_queries {name})" in cmd for cmd in group["commands"]))

    def test_binary_json_fixture_does_not_block_other_experiments(self):
        bad = self.home / "padded.json"
        data = {replay.LAB / bad: b'{"x": 1}\x98', replay.LAB / self.record: b"{}",
                replay.LAB / self.entry: b"pass"}
        inventory = b"\0".join(str(p).encode() for p in data)
        with patch.object(replay.graph, "git", return_value=inventory), \
             patch.object(replay.graph, "regular", return_value=True), \
             patch.object(Path, "read_bytes", lambda p: data[p.relative_to(replay.graph.ROOT)]), \
             patch.object(Path, "stat") as stat:
            stat.return_value.st_size = 12
            graph = replay.live()
        self.assertEqual(graph.coverage(self.entry, [self.record]), ({self.entry}, {self.record}))
        with self.assertRaisesRegex(ValueError, "invalid JSON encoding"):
            graph.coverage(self.entry, [bad])

    def test_revision_check_rejects_self_consistent_edited_snapshot(self):
        path = Path("_refactor/replay_audit.py")
        data = (replay.graph.ROOT / replay.LAB / path).read_bytes()
        oid = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        manifest = {"support": {}, "recorded": {}, "revision": self.case.revision,
                    "supplemental": {str(path): hashlib.sha256(data).hexdigest()}}

        def row(digest):
            return f"100644 blob {digest}\t{replay.LAB / path}\0".encode()

        with patch.object(replay.graph, "git", side_effect=[row(oid), row("0" * 40), b""]) as git:
            replay.verify_revision(manifest)
            self.assertEqual(git.call_args.args[-2:], ("--", str(replay.LAB / path)))
            self.assertIn("--literal-pathspecs", git.call_args.args)
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "Files differ"):
                    replay.verify_revision(manifest)

    def test_history_uses_original_blobs_without_live_coverage(self):
        blobs = {p: hashlib.sha1(str(p).encode()).hexdigest() for p in self.g.sha}
        hashes = {oid: self.g.sha[p] for p, oid in blobs.items()}
        del self.g.sha[self.helper]
        name = "spectral_150_160"
        output = io.StringIO()
        with patch.object(replay, "read_manifest", return_value=self.saved), \
             patch.object(replay, "revision_blobs", return_value=blobs), \
             patch.object(replay, "blob_hashes", return_value=hashes), \
             patch.object(replay, "live", side_effect=AssertionError("unexpected scan")), redirect_stdout(output):
            self.assertEqual(replay.main(["audit", name, "--mode", "history"]), 0)
            self.assertFalse(replay.audit(self.g, [name]))
        self.assertIn("History 1/1", output.getvalue())
        self.assertIn("Current 0/1", output.getvalue())
        self.assertIn(f"missing: {self.helper}", output.getvalue())

    def test_history_failure_does_not_hide_current_match(self):
        name = "spectral_150_160"
        output = io.StringIO()
        with patch.object(replay, "live", return_value=self.g), \
             patch.object(replay, "read_manifest", return_value=self.saved), \
             patch.object(replay, "revision_blobs", return_value={}) as read, redirect_stdout(output):
            self.assertEqual(replay.main(["audit", name, "--mode", "current"]), 0)
            read.assert_not_called()
            self.assertEqual(replay.main(["audit", name, "--details"]), 1)
        self.assertIn("Historical mismatch", output.getvalue())
        self.assertIn("Current 1/1", output.getvalue())

    def test_history_rejects_redirection_incomplete_and_changed_pins(self):
        with patch.object(replay, "revision_blobs", return_value={}) as read:
            for bad in (dict(self.saved, revision="0"*40), dict(self.saved, entry="../other.py"),
                        dict(self.saved, recorded={}), dict(self.saved, supplemental={"../bad": "a"*64}),
                        dict(self.saved, supplemental=self.saved["recorded"])):
                with self.assertRaises(ValueError):
                    replay.verify_history(self.case, bad, {})
            read.assert_not_called()
            read.return_value = {p: "a"*40 for p in self.g.sha}
            with self.assertRaisesRegex(ValueError, "Historical mismatch"):
                replay.verify_history(self.case, self.saved, {"a"*40: "b"*64})

    def test_batch_hashes_binary_content_and_rejects_incomplete_objects(self):
        oid = "a"*40
        data = b"one\n\x00two"
        batch = f"{oid} blob {len(data)}\n".encode() + data + b"\n"
        with patch.object(replay.subprocess, "check_output", side_effect=[batch, batch[:-2], b"missing\n"]):
            self.assertEqual(replay.blob_hashes([oid]), {oid: hashlib.sha256(data).hexdigest()})
            for _ in range(2):
                with self.assertRaises(ValueError):
                    replay.blob_hashes([oid])

    def test_validate_cli_and_inspect_missing_hashes(self):
        for path in ("/etc/passwd", "../outside", "x/../../outside"):
            with self.assertRaises(ValueError):
                replay.local(path)
        with patch.object(replay, "live", return_value=self.g), redirect_stdout(io.StringIO()):
            self.assertEqual(replay.main(["inspect", str(self.entry), str(self.record)]), 1)
            self.g.edge(self.inner, self.helper, "hash_ref")
            self.assertEqual(replay.main(["inspect", str(self.entry), str(self.record)]), 0)
            bad = dict(self.saved, revision="0" * 40)
            with patch.object(replay, "read_manifest", return_value=bad):
                self.assertEqual(replay.main(["audit", "spectral_150_160"]), 1)

    def test_replay_pin_requires_exact_path_and_digest(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        src = replay.graph.REPLAY_DIR / "example.json"
        dst = replay.LAB / self.helper
        scanner = replay.graph.Graph(db, {src, dst})
        scanner.records(src, json.dumps(self.saved))
        db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(dst), self.g.sha[self.helper]))
        scanner.link_pins()
        self.assertEqual(db.execute("SELECT dst,kind,detail FROM edges").fetchall(),
                         [(str(dst), "replay_pin", "supplemental")])
        self.assertTrue(db.execute("SELECT 1 FROM gaps WHERE reason='replay pin drift'").fetchone())

    def test_file_finder_only_resolves_guarded_first_choice(self):
        tree = ast.parse("""
def find():
    path = Path(__file__).resolve().parents[2] / '_lib' / 'receipt.py'
    if path.is_file():
        return path
    return fallback()

def load():
    module = find()
    spec_from_file_location('a', str(module))

def shadow(find):
    spec_from_file_location('b', find())
""")
        source = replay.LAB / "FORMALGEN/formalgen/example.py"
        self.assertEqual(list(replay.graph.impact.file_loads(tree, source)),
                         [(replay.LAB / "_lib/receipt.py", 10), (None, 13)])
