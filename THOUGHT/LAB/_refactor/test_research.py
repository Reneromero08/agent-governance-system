"""Offline contracts for the bounded Lab research map and review history."""
from contextlib import ExitStack
from hashlib import sha256
import io
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import ags_graph as cli, experiment_map as em, research as r
else:
    import ags_graph as cli
    import experiment_map as em
    import research as r


def digest(data):
    return sha256(data).hexdigest()


class SharedMathRoutes(unittest.TestCase):
    def test_shared_runtime_and_numeric_routes_require_current_code(self):
        queries = {
            "Boundary Law proof history": "_lib/verification/history.py",
            "CatOS CW08": "_tools/cw08.py",
            "Compass file protocol": "_lib/experiments/compass.py",
            "Compass evidence envelopes": "_lib/evidence/compass.py",
            "Q17 geometry": "_lib/numerics/geometry.py",
            "Lab import plan": "_lib/runtime/imports.py",
            "Compass statement locks": "_lib/verification/locked.py",
            "Compass proof guards": "_tools/proof_guards.py",
            "QCAT silent proofs": "_tools/qcat_proofs.py",
            "observer measurement formats": "_lib/experiments/measurements.py",
            "observer guest harness": "_lib/experiments/guest.py",
            "native cartridge audit": "_lib/verification/holo.py",
            "oversized Compass predictions": "_tools/prediction_replay.py",
            "protected first capture": "_lib/experiments/outputs.py",
            "versioned result replay": "_tools/result_replay.py",
            "new experiment scaffold": "_tools/scaffold.py",
            "nested Compass input provenance": "_tools/compass_input_replay.py",
            "HFS5 historical generation": "_lib/verification/holo_history.py",
            "transitive package origins": "_lib/runtime/packages.py",
            "architecture drift": "_tools/lab_drift.py",
            "safe experiment capture": "_lib/experiments/__init__.py",
            "standard experiment templates": "_tools/templates/README.md",
            "QCAT proof writer": "_lib/verification/proof.py",
            "Compass Pillow PNG": "_lib/figures.py",
            "Eigen Buddy distilled scorer": "_lib/eigen_inference.py",
            "synthetic minimal bundle": "AGENTS/cat_chat/tests/cat_chat_bundles.py",
            "Compass cartridge SHA256SUMS": "_tools/compass_inventory.py",
            "Lean verification QCAT": "_lib/verification/__init__.py",
            "witness registry": "_tools/witness_replay.py",
            "Lab launcher": "_tools/lab.py",
            "Q16 sampling": "_lib/numerics/__init__.py",
            "weights tensor hashing": "_lib/numerics/__init__.py",
            "binary determinant bitsliced": "_lib/numerics/__init__.py",
            "Wave 75 timing": "_lib/numerics/__init__.py",
            "duplicate short helpers": "_tools/lab_inventory.py",
        }
        memory = r.read_registry(r.MEMORY)
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(r.graph.SCHEMA)
        for source in set(queries.values()):
            path = r.LAB / source
            db.execute("INSERT INTO files(path,sha,tracked) VALUES(?,?,1)",
                       (str(path), r.graph.digest(path)))
        for term, source in queries.items():
            hits = list(r.cards(db, term, cli.valid, memory, set(), implementations=True))
            self.assertTrue(any(source in hit for hit in hits), (term, hits))
        db.execute("UPDATE files SET sha=?", ("0" * 64,))
        self.assertEqual(list(r.cards(db, "Q16 sampling", cli.valid, memory, set(), implementations=True)), [])

    def test_registered_helpers_resolve_to_current_sources(self):
        memory = r.read_registry(r.MEMORY)
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(r.graph.SCHEMA)
        for module in ("modular_rank", "spectral", "stats"):
            path = r.LAB / "_lib" / (module + ".py")
            db.execute("INSERT INTO files(path,sha,tracked) VALUES(?,?,1)",
                       (str(path), r.graph.digest(path)))
        for term, symbol in (("GF(2) rank", "gf2_rank_bits"), ("participation ratio", "participation_ratio"),
                             ("bootstrap median", "bootstrap_ci")):
            hits = list(r.cards(db, term, cli.valid, memory, set(), implementations=True))
            self.assertTrue(any(symbol in hit for hit in hits), (term, hits))
        hits = list(r.cards(db, "shared math", cli.valid, memory, set(), implementations=True))
        self.assertEqual(len(hits), 3)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(r.graph.SCHEMA)
        self.files = {}
        self.memory = {"checks": {}, "findings": []}
        self.history = []
        for mock in (
            patch.object(r, "read_registry", lambda p: self.memory if p == r.MEMORY else self.history),
            patch.object(r.graph, "regular", lambda p: p in self.files),
            patch.object(r.graph, "digest", lambda p: digest(self.files[p])),
            patch.object(Path, "read_bytes", lambda p: self.files[p.relative_to(r.graph.ROOT)]),
            patch.object(Path, "open", lambda p, *a, **k: io.BytesIO(
                self.files[p.relative_to(r.graph.ROOT)])),
            patch.object(Path, "read_text", lambda p: p.read_bytes().decode()),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        self.index = r.LAB / "FORMULA/active/v2_3/INDEX.md"
        self.put(self.index, "| Q31 | x | OPEN | - | 0 | - | 0 | q31_compass |\n")

    def put(self, path, text, tracked=True):
        data = text.encode()
        self.files[path] = data
        self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?, ?,0)",
                        (str(path), digest(data), len(data), tracked))
        self.db.executemany("INSERT OR REPLACE INTO research_targets VALUES(?,?,?,?)",
                            r.graph.research_targets(path, text))
        return digest(data)

    def ask(self, term, **kwargs):
        args = dict(command="research", term=term, kind=None, limit=3, no_vault=True,
                    vault=False, against=None, to=None, include_reviewed=False)
        args.update(kwargs)
        with ExitStack() as stack:
            return list(cli.query(SimpleNamespace(**args), self.db, stack))

    def test_brief_and_alerts_require_current_controls_and_scoped_sha_links(self):
        left, right = r.LAB / "FORMULA/a/result.md", r.LAB / "CAT_CAS/b/tape.json"
        test = r.LAB / "_refactor/control.py"
        pair = {str(p): self.put(p, p.name) for p in (left, right)}
        info = dict(key="cuts", names=["Q57"], question="same?", result="distinct",
                    limit="sample", reuse="probe", next="repeat", test="test_cut")
        self.put(r.LAB / "_refactor/reviewed_connections.json", json.dumps([
            dict(pair=pair, receipt={str(test): self.put(test, "original")}, brief=info)]))
        source = r.LAB / "EIGEN_HOLO/trial/log.md"
        for path, basis in [(source, "sha256"), (r.LAB / "FORMULA/x/log", "sha256"),
                            (r.LAB / "OTHER/archive/log", "sha256"),
                            (r.LAB / "OTHER/x/log", "ambiguous")]:
            self.put(path, str(path))
            self.db.execute("INSERT INTO edges VALUES(?,?,'hash_ref',?,1,'')",
                            (str(path), str(left), basis))
        def alerts(lane="CAT_CAS/b"):
            return list(r.connections_for_lanes(self.db, cli.valid, {lane}))
        self.assertEqual(alerts("CAT_CAS/beta"), [])
        self.assertEqual([a[:2] for a in alerts()], [("cuts", "EIGEN_HOLO/trial/log.md")])
        self.assertIn("Result | distinct", list(r.brief(self.db, "q57", cli.valid)))
        self.files[source] = b"drift"
        self.assertEqual(alerts(), [])
        self.put(source, str(source))
        self.put(test, "changed")
        self.assertEqual(alerts(), [])
        self.assertIn("Recheck cuts", next(r.brief(self.db, "cuts", cli.valid)))

    def test_folder_fallback_points_to_matching_reviewed_keys_without_leaking(self):
        folder = r.LAB / "EIGEN_HOLO/eigen_buddy"
        left, right = folder / "README.md", r.LAB / "CAT_CAS/b/tape.json"
        control = folder / "controls/run.json"
        pair = {str(p): self.put(p, p.name) for p in (left, right)}
        receipt = {str(control): self.put(control, "run")}
        info = dict(key="phase", names=["Phase Alias"], question="secret question",
                    result="secret result", limit="secret limit", reuse="secret reuse",
                    next="secret next", test="test_phase")
        other = r.LAB / "FORMULA/other/README.md"
        noise_pair = {str(p): self.put(p, p.name) for p in (other, r.LAB / "OTHER/x.md")}
        noise = dict(info, key="otherkey", names=["Other Alias"])
        self.put(r.LAB / "_refactor/reviewed_connections.json", json.dumps([
            dict(pair=pair, receipt=receipt, brief=info),
            dict(pair=noise_pair, receipt={str(other): self.put(other, "noise")}, brief=noise)]))
        lines = list(r.brief(self.db, "EIGEN_HOLO/eigen_buddy", cli.valid))
        text = "\n".join(lines)
        self.assertIn("Reviewed | ags-graph brief phase", text)
        self.assertNotIn("otherkey", text)
        for secret in ("secret question", "secret result", "secret limit", "secret reuse", "secret next"):
            self.assertNotIn(secret, text)
        self.assertNotIn("Reviewed |", "\n".join(r.brief(self.db, ".", cli.valid)))
        self.put(control, "drift")
        lines = list(r.brief(self.db, "EIGEN_HOLO/eigen_buddy", cli.valid))
        text = "\n".join(lines)
        self.assertIn("Recheck phase | ags-graph brief phase", text)
        self.assertNotIn("Reviewed |", text)
        self.assertNotIn("secret result", text)

    def test_brief_registry_drift_hint_and_recovery_do_not_expose_stale_data(self):
        folder = r.LAB / "EIGEN_HOLO/eigen_buddy"
        left, right = folder / "README.md", r.LAB / "CAT_CAS/b/tape.json"
        control = folder / "controls/run.json"
        pair = {str(p): self.put(p, p.name) for p in (left, right)}
        receipt = {str(control): self.put(control, "run")}
        info = dict(key="phase", names=["Phase Alias"], question="secret question",
                    result="secret result", limit="secret limit", reuse="secret reuse",
                    next="secret next", test="test_phase")
        registry = r.LAB / "_refactor/reviewed_connections.json"
        entry = dict(pair=pair, receipt=receipt, brief=info)
        self.put(registry, json.dumps([entry]))
        self.files[registry] = b"{unparseable drift"
        with self.assertRaises(ValueError) as caught:
            list(r.brief(self.db, "phase", cli.valid))
        message = str(caught.exception)
        self.assertIn("No indexed Lab path for phase", message)
        self.assertIn("ags-graph status", message)
        self.assertIn("retry", message.casefold())
        self.assertIsInstance(caught.exception, em.NoIndexedPath)
        listing = "\n".join(r.brief(self.db, "", cli.valid))
        self.assertIn("ags-graph status", listing)
        self.assertIn("retry", listing.casefold())
        self.assertNotIn("phase |", listing)
        folder_text = "\n".join(r.brief(self.db, r.relative(folder), cli.valid))
        self.assertIn(r.relative(folder), folder_text)
        self.assertNotIn("Reviewed |", folder_text)
        for text in (message, listing, folder_text):
            for secret in ("secret question", "secret result", "secret limit",
                           "secret reuse", "secret next"):
                self.assertNotIn(secret, text)
        self.put(registry, json.dumps([entry]))
        self.assertIn("Result | secret result", "\n".join(r.brief(self.db, "phase", cli.valid)))
        self.assertIn("phase | secret question", "\n".join(r.brief(self.db, "", cli.valid)))
        with self.assertRaises(ValueError) as fresh:
            list(r.brief(self.db, "unknown", cli.valid))
        self.assertIsInstance(fresh.exception, em.NoIndexedPath)
        self.assertEqual(str(fresh.exception), "No indexed Lab path for unknown")

    def test_brief_drift_preserves_invalid_and_ambiguous_paths(self):
        registry = r.LAB / "_refactor/reviewed_connections.json"
        self.put(registry, "[]")
        self.files[registry] = b"[]\n"
        with self.assertRaisesRegex(ValueError, "^Expected a Lab path") as invalid:
            list(r.brief(self.db, "../escape", cli.valid))
        self.assertNotIsInstance(invalid.exception, em.NoIndexedPath)
        for name in ("one", "two"):
            self.put(r.LAB / "FORMULA" / name / "shared" / "README.md", "guide")
        with self.assertRaisesRegex(ValueError, "^Ambiguous Lab folder") as ambiguous:
            list(r.brief(self.db, "shared", cli.valid))
        self.assertNotIsInstance(ambiguous.exception, em.NoIndexedPath)

    def test_brief_without_indexed_registry_keeps_original_behavior(self):
        with self.assertRaises(ValueError) as missing:
            list(r.brief(self.db, "unknown", cli.valid))
        self.assertEqual(type(missing.exception), em.NoIndexedPath)
        self.assertEqual(str(missing.exception), "No indexed Lab path for unknown")
        self.assertEqual(list(r.brief(self.db, "", cli.valid)), [])

    def test_question_groups_current_tracked_targets_and_keeps_authority(self):
        folder = r.COMPASS / "worlds"
        topic = "CORE_TARGET: Q31 test navigation\n"
        self.put(folder / "README.md", topic)
        self.put(folder / "probe.py", topic)
        self.put(folder / "nested/controls.py", topic)
        self.put(r.COMPASS / "draft/README.md", topic, tracked=False)
        self.put(r.LAB / "FORMALGEN/examples/README.md", topic)
        routes = list(cli.search(self.db, "find", "Q31", 3))
        self.assertIn("Q31 OPEN", routes[0])
        self.assertIn("1 Compass investigation, 1 FORMALGEN investigation", routes[1])
        self.assertIn("worlds/README.md:1", routes[1])
        self.assertEqual(len(self.ask("navigation", kind="target")), 2)
        self.assertEqual(len(self.ask("Q31", limit=1)), 1)
        self.files[folder / "README.md"] = b"updated"
        self.assertNotIn("worlds/README", self.ask("Q31", kind="target")[0])

    def test_topics_keep_nested_investigations_without_repeating_every_driver(self):
        root = r.COMPASS / "family"
        for name in ("one", "two"):
            self.put(root / name / "PROTOCOL.md", "CORE_TARGET: Q31 and Q34 narrow observations")
            self.put(root / name / "driver.py", "CORE_TARGET: Q31 and Q34 narrow observations")
        self.put(root / "two/BAND225.md", "CORE_TARGET: Q34 test a second observation")
        self.put(root / "two/run225.py", "CORE_TARGET: Q34 test a second observation")
        self.put(root / "one/BRANCH.md", "CORE_TARGET: Q34 draft", tracked=False)
        self.put(r.COMPASS / "outside/guide.md", "CORE_TARGET: Q34 elsewhere")
        args = dict(command="map", topics=True, json=True)
        report = json.loads(self.ask("family", **args)[0])
        entries = report["investigations"]
        self.assertEqual(len(entries), 3)
        self.assertEqual(len({e["folder"] for e in entries}), 2)
        self.assertEqual(sum(e["guide"].endswith("BAND225.md") for e in entries), 1)
        self.assertEqual(len(self.ask("family", command="map", topics=True, json=False, limit=1)), 2)
        self.assertEqual(len(self.ask("narrow observations", kind="target")), 2)
        self.files[root / "two/BAND225.md"] = b"edited"
        self.assertIn("run225.py", self.ask("second observation", kind="target")[0])
        with self.assertRaisesRegex(ValueError, "folder"):
            self.ask(r.relative(root / "two/driver.py"), **args)

    def test_board_and_memory_remain_distinct_and_move_with_evidence(self):
        self.enterContext(patch.object(r.board, "markdown_mode", return_value=True))
        p = r.LAB / "EIGEN_HOLO/report.md"
        text = "A negative control."
        self.put(p, "Heading\n\n" + text)
        self.memory["findings"].append(dict(
            source=r.relative(p), paragraph=digest(text.encode()), kind="limit",
            questions=[31], topics="shift control", finding="Only under fixed shifts."))
        self.put(r.LAB / "HORMIGUA_MESSAGE_BOARD.md",
                 "## 2026-12-13 | TEST-01 · Shift check\n\n**For** `shift`")
        result = self.ask("shift", kind="memory")
        self.assertIn("report.md:3", result[0])
        self.assertIn("[board]", result[1])
        self.assertIn(r.board.FEED, result[1])
        self.assertIn("Only under", self.ask("Q31", kind="memory")[0])
        self.put(p, text)
        self.assertIn("report.md:1", self.ask("shift", kind="memory")[0])
        self.put(p, "A changed control.")
        self.assertTrue(self.ask("shift", kind="memory")[0].startswith("[recheck]"))

    def test_research_shows_one_current_tracked_handoff_inside_limit(self):
        self.enterContext(patch.object(r.board, "markdown_mode", return_value=False))
        folder = r.LAB / "_refactor/handoffs"
        def handoff(tag, state):
            return (f"## 2026-12-14 | {tag} · Sample\n**For** `bridge_lane`\n"
                    f"**From** One\n**To** Two\n**State** {state}\nPrivate body")
        first = folder / "ASK-01.md"
        self.put(first, handoff("ASK-01", "Request"))
        self.put(folder / "LAB-02.md", handoff("LAB-02", "Replayed"))
        self.put(folder / "LOCAL-03.md", handoff("LOCAL-03", "Request"), tracked=False)
        self.put(folder / "BAD-04.md", handoff("BAD-04", "Typo"))
        for kind in (None, "memory"):
            line, = self.ask("bridge_lane", kind=kind, limit=1)
            self.assertIn("[board]", line)
            self.assertIn("--one ASK-01", line)
            self.assertNotIn("Private body", line)
        self.files[first] = b"changed"
        line, = self.ask("bridge lane", kind="memory")
        self.assertIn("--one LAB-02", line)
        self.assertFalse(self.ask("bridge lane", kind="reuse"))

    def test_reuse_requires_current_source_and_implementation(self):
        doc = r.LAB / "example/README.md"
        lib = r.LAB / "_lib/measure.py"
        self.put(doc, "A measured result")
        self.memory["findings"].append(dict(
            source=r.relative(doc), paragraph=digest(self.files[doc]), kind="reported",
            questions=[31], topics="measure", finding="Test first", reuse=r.relative(lib)))
        self.assertFalse(self.ask("Q31", kind="reuse"))
        self.put(lib, "def measure(): pass")
        self.assertIn("measure.py", self.ask("Q31 measure", kind="reuse")[0])
        self.files[doc] = b"unindexed"
        self.assertFalse(self.ask("Q31", kind="reuse"))

    def test_question_leads_reject_other_folders_and_already_tested_methods(self):
        src = r.COMPASS / "worlds/README.md"
        self.put(src, "CORE_TARGET: Q31")
        point = dict(path=str(src), tracked=True, lines={"xor": 6})
        other = dict(point, path=str(r.COMPASS / "other/check.py"))
        lead = dict(source=point, target=other, check="Compare methods.")
        self.memory["checks"][str(src)] = dict(tested_method=["xor"])
        pair = frozenset([(str(src), "abc"), (other["path"], "def")])
        with patch.object(r.graph, "suggestions", return_value=[
                dict(lead, source=other), lead]), patch.object(r, "reviews", return_value={pair}):
            self.assertFalse(self.ask("Q31", kind="lead"))
            self.assertEqual(len(self.ask("Q31", kind="lead", include_reviewed=True)), 1)

    def test_rejected_method_follows_only_a_current_endpoint_and_refills_the_page(self):
        p = str(self.index)
        self.memory["checks"][p] = {"rejected_method": ["joint", "shift", "xor"]}
        pair = frozenset([(p, "abc"), ("previous", "def")])
        point = dict(path=p, lines={"joint": 1, "shift": 2, "xor": 3})
        other = dict(path="new partner", lines={"walsh": 1})
        hit = dict(kind="transfer", source=point, target=other)
        reverse = dict(hit, source=other, target=point)
        different = dict(hit, source=dict(point, lines={"orbit": 1}))
        note = dict(hit, source=other, target=dict(path="vault/note.md", lines={"shift": 2}))

        def page(pairs, limit, automatic=False):
            return r.suggestions(self.db, "scope", None, None, limit, None, self.memory, pairs, automatic)
        for bad in (hit, reverse):
            with patch.object(r.graph, "suggestions", side_effect=lambda *a, **k: [bad, different][:a[4]]):
                self.assertEqual(page({pair}, 1), [different])
                self.assertEqual(page(set(), 1), [bad])
        copy = dict(hit, kind="copy")
        with patch.object(r.graph, "suggestions", return_value=[hit, copy, note]):
            self.assertEqual(page({pair}, 2, True), [copy, note])

    def test_broad_map_counts_children_once_and_uses_only_existing_routes(self):
        self.put(r.COMPASS / "PROTOCOL.md", "CORE_TARGET: Q31")
        for name in ("one", "two"):
            self.put(r.COMPASS / name / "README.md", "CORE_TARGET: Q31")
        self.memory["routes"] = {"31": r.relative(r.COMPASS / "two")}
        self.assertIn("2 Compass", self.ask(None)[1])
        self.assertIn("/two/", self.ask("Q31", kind="target")[0])
        self.files[r.COMPASS / "two/README.md"] = b"changed"
        self.assertIn("/one/", self.ask("Q31", kind="target")[0])

    def test_opt_in_scope_preserves_only_the_reviewed_method(self):
        a, b = r.LAB / "a.py", r.LAB / "b.py"
        check, feed = r.LAB / "probe.py", r.LAB / "inputs.json"
        data = "import math\nDIR='v1'\ndef f(x):\n    return math.sqrt(x)\n"
        h = self.put(b, data)
        self.history.append({"pair": {str(a): self.put(a, "partner"), str(b): h},
                             "receipt": {str(check): self.put(check, "run")}})
        self.memory["checks"][str(a)] = {
            "inputs": {str(feed): self.put(feed, "[]")},
            "scope": dict(file=str(b), original=h, function="f", sha256=r.symbol_hash(data, "f")),
        }
        def reviewed():
            return cli.reviewed_pairs(self.db)
        self.assertTrue(reviewed())
        changed = data.replace("v1", "v2")
        new = self.put(b, changed)
        self.assertIn((str(b), new), next(iter(reviewed())))
        for edit in (changed.replace("sqrt", "sin"), changed.replace("math\n", "cmath as math\n"),
                     changed + "\nmath = object()", changed + "\ndef f(x): return x"):
            self.put(b, edit)
            self.assertFalse(reviewed())
        self.put(b, changed)
        self.put(feed, "[0]")
        self.assertFalse(reviewed())
        self.put(feed, "[]")
        self.put(check, "changed")
        self.assertFalse(reviewed())
        self.put(check, "run")
        self.put(a, "changed")
        self.assertFalse(reviewed())

    def test_one_vault_hypothesis_inside_budget_and_optional_fallback(self):
        self.put(r.COMPASS / "blind/README.md", "CORE_TARGET: Q31 blind probes")
        point = dict(path=str(r.COMPASS / "blind/example.py"), tracked=True, lines={"xor": 9})
        lead = dict(source=point, target=point, check="Check against scrambled inputs.")
        note = dict(lead, target=dict(point, path="vault/test.md"))
        with patch.object(cli, "vault_view", return_value=SimpleNamespace(db=self.db, close=lambda: None)), \
             patch.object(r.graph, "suggestions", return_value=[lead, note]):
            result = self.ask("Q31", no_vault=False, limit=2)
            self.assertEqual(len(result), 2)
            self.assertIn("vault/test.md", result[1])
            self.assertIn("[hypothesis]", result[1])
        with patch.object(cli, "vault_view", side_effect=OSError), \
             patch.object(r.graph, "suggestions", return_value=[lead]):
            self.assertIn("example.py", self.ask("Q31", no_vault=False)[1])
            with self.assertRaisesRegex(ValueError, "vault"):
                self.ask("Q31", no_vault=False, vault=True)
