"""Exercise live indexing in memory, without a checkout copy or background tasks."""
import hashlib
import json
from pathlib import Path
import sqlite3
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import live_graph as live, ags_graph as cli, graph_search as engines
else:
    import live_graph as live
    import ags_graph as cli
    import graph_search as engines


class DirectoryChecks(unittest.TestCase):
    def test_shared_ancestors_rechecked_each_poll_and_links_never_descended(self):
        root = Path("/example")
        branch = root / "branch"
        seen = []

        def inspect(path):
            seen.append(path)
            return SimpleNamespace(st_mode=stat.S_IFDIR)

        with patch.object(Path, "lstat", inspect):
            checked = {root: True}
            self.assertTrue(live.graph.impact.real_directory(branch / "a", checked))
            self.assertTrue(live.graph.impact.real_directory(branch / "b", checked))
            self.assertEqual(seen, [branch, branch / "a", branch / "b"])
        with patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=stat.S_IFLNK)) as check:
            self.assertFalse(live.graph.impact.real_directory(branch / "a", {root: True}))
            check.assert_called_once_with()


class DocumentSyncTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE documents(path TEXT PRIMARY KEY,sha);
            CREATE TABLE excerpts(path,sha,text);
            INSERT INTO documents VALUES('old.md','hash');
            INSERT INTO excerpts VALUES('old.md','hash','old');
        """)
        for mock in [patch.object(engines, "defer_index", return_value=False),
                     patch.object(engines, "record")]:
            mock.start()
            self.addCleanup(mock.stop)

    def sync(self, keep):
        with self.db:
            indexed = dict(self.db.execute("SELECT * FROM documents"))
            cached = dict(self.db.execute("SELECT path,sha FROM excerpts"))
            rows = [(p, h, "text") for p, h in keep.items() if not indexed.get(p) == cached.get(p) == h]
            return engines.sync_documents(self.db, keep, indexed, cached, rows, {}, None)

    def test_only_deletion_and_then_noop(self):
        with patch.object(engines, "docs_run", return_value=0) as worker:
            self.assertTrue(self.sync({}))
            self.assertFalse(self.sync({}))
            worker.assert_called_once_with(dict(rows=[], removed=["old.md"], expected=0))
        self.assertEqual(list(self.db.execute("SELECT * FROM excerpts")), [])

    def test_partial_rename_then_reverted_checkout(self):
        with patch.object(engines, "docs_run", side_effect=OSError):
            with self.assertRaises(OSError):
                self.sync({"new.md": "hash"})
        with patch.object(engines, "docs_run", return_value=1) as worker:
            self.sync({"old.md": "hash"})
            worker.assert_called_once_with(dict(rows=[("old.md", "hash", "text")],
                                                removed=["new.md"], expected=1))
        self.assertEqual(list(self.db.execute("SELECT * FROM excerpts")), [("old.md", "hash", "old")])

    def test_delete_requires_matching_acknowledgments(self):
        key = hashlib.sha256(b"old.md").hexdigest()
        for items in ([], [{"delete": {"_id": key, "status": 429}}],
                      [{"delete": {"_id": "wrong", "status": 200}}]):
            with self.assertRaises(ValueError):
                engines.prune_documents(lambda *a, **kw: {"items": items}, ["old.md"])


class SymbolPolicyTests(unittest.TestCase):
    def setUp(self):
        sample = patch.object(engines, "memory_pressure", return_value=None)
        sample.start()
        self.addCleanup(sample.stop)
        peak = patch.object(engines, "worker_peak", return_value=0)
        peak.start()
        self.addCleanup(peak.stop)

    def test_calls_key_excludes_only_data_and_reports(self):
        source = {"code.py": "v1", ".gitignore": "rules", "Proof.lean": "proof"}
        key = engines.call_generation(source, {})
        for extra in ("new/results.json", "logs.jsonl", "REPORT.md"):
            self.assertEqual(key, engines.call_generation({**source, extra: "draft"}, {}))
        for extra in ("code.py", "Proof.lean", "Cargo.toml", "new/.gitignore", "new.c"):
            self.assertNotEqual(key, engines.call_generation({**source, extra: "change"}, {}))
        self.assertNotEqual(key, engines.call_generation(source, {"checkout": "pin"}))
        self.assertEqual(key, engines.call_generation(dict(reversed(source.items())), {}))
        self.assertFalse(engines.index_current("calls", {"format": 3, "generation": key}, key))
        self.assertTrue(engines.index_current("semantic", {"format": 2, "generation": key}, key))
        self.assertFalse(engines.index_current("docs", {"format": 2, "generation": key}, key))
        self.assertTrue(engines.index_current("docs", {"format": 3, "generation": key}, key))

    def test_native_manifest_overrides_data_and_report_shortcuts(self):
        files = {"report.md": "a", "data.tsv": "b", "image.png": "c"}
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE file_hashes(rel_path)")
            db.executemany("INSERT INTO file_hashes VALUES(?)", [("report.md",), ("data.tsv",)])
            with patch.object(Path, "is_file", return_value=True), \
                 patch.object(live.graph, "readonly", return_value=db), \
                 patch.object(engines, "closing", side_effect=lambda connection: connection):
                key = engines.call_key(live, files, {})
                for name in ("report.md", "data.tsv"):
                    self.assertNotEqual(key, engines.call_key(live, {**files, name: "new"}, {}))
                self.assertEqual(key, engines.call_key(live, {**files, "image.png": "new"}, {}))
                self.assertNotEqual(key, engines.call_key(live, {**files, "other.png": "c"}, {}))
        db.close()

    def test_semantic_key_follows_worker_extensions(self):
        files = {"a.PY": "a", "docs.md": "b", "sample.png": "c"}
        self.assertEqual(engines.semantic_generation(files, {}, "old"), "old")
        def key(data):
            return engines.semantic_generation(data, {"extensions": [".py", ".md"]}, "all")
        self.assertEqual(key(files), key({**files, "sample.png": "new"}))
        for name in ("a.PY", "docs.md", "new.py"):
            self.assertNotEqual(key(files), key({**files, name: "new"}))
        self.assertNotEqual(key(files), key({"a.PY": "a"}))

    def test_semantic_walk_rechecks_shared_parents_and_rejects_links(self):
        parent = engines.ROOT / "mod"
        names = ["mod/a.py", "mod/b.PY", "skip.bin"]
        checks = []
        def inspect(path):
            checks.append(path)
            mode = stat.S_IFDIR if path in (parent, engines.ROOT) else stat.S_IFREG
            return SimpleNamespace(st_mode=mode)

        with patch.object(Path, "resolve", return_value=engines.ROOT), patch.object(Path, "lstat", inspect):
            self.assertEqual(list(engines.semantic_paths(names, {".py"})),
                             [parent / "a.py", parent / "b.PY"])
            self.assertEqual(checks.count(parent), 2)
            with self.assertRaises(ValueError):
                list(engines.semantic_paths(["../outside.py"], {".py"}))
            with self.assertRaises(ValueError):
                list(engines.document_paths([Path("AGENTS.md")]))
            walk = engines.document_paths([Path("mod/report.md")])
            self.assertEqual(next(walk), Path("mod/report.md"))
            with patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=stat.S_IFLNK)):
                with self.assertRaisesRegex(ValueError, "directory changed"):
                    next(walk)
                with self.assertRaisesRegex(ValueError, "input type"):
                    list(engines.semantic_paths(["linked.py"], {".py"}))

    def test_tracked_inventory_keeps_raw_names_and_gitlinks(self):
        entries = (b"100644 abc 0\twith space\tand tab.py\0"
                   b"100644 def 2\tconflict.py\0" b"100644 abc 3\tconflict.py\0"
                   b"160000 fed 0\tvendor/sub module\0")
        with patch.object(live.graph, "git", return_value=entries) as run:
            paths, pins = live.graph.tracked_inventory()
        run.assert_called_once_with("ls-files", "-sz", "--", ".", ":(top,exclude)AGENTS.md")
        self.assertEqual(paths, {Path("with space\tand tab.py"), Path("conflict.py"), Path("vendor/sub module")})
        self.assertEqual(pins, {"vendor/sub module": "fed"})

    def test_frontier_names_are_stable_until_next_pass(self):
        root = "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/"
        known = root + "one/first.py"
        new = root + "one/second.py"
        proof = "THOUGHT/LAB/FORMALGEN/Lock.lean"
        names = [known, proof, "other/file.py", root + "report.md"]
        before = engines.source_rules(names)
        self.assertEqual(before, engines.source_rules(reversed(names)))
        self.assertIn(b"/THOUGHT/LAB/**/*.py", before.splitlines())
        self.assertIn(("!/" + proof).encode(), before.splitlines())
        self.assertIn(("!/" + known).encode(), before.splitlines())
        self.assertNotIn(new.encode(), before)
        self.assertNotIn(b"file.py", before)
        self.assertEqual(before, engines.source_rules(names + [root + "results.json"]))
        self.assertIn(("!/" + new).encode(), engines.source_rules(names + [new]).splitlines())
        for unsafe in ("a*.py", "a?.py", "a[b].py", "a\n!read.py", "../other.py"):
            self.assertEqual(engines.source_rules(names + [root + unsafe]), b"")

    def test_new_sources_wait_one_pass_and_invalidate_the_published_key(self):
        root = "THOUGHT/LAB/CAT_CAS/active/"
        files = {root + "lane/main.c": "v1"}
        first = engines.source_rules(files)
        key = engines.call_generation(files, {})
        # A change to an existing input remains visible to native verification.
        files[root + "lane/main.c"] = "v2"
        self.assertEqual(engines.source_rules(files), first)
        self.assertNotEqual(engines.call_generation(files, {}), key)
        new = [root + "parallel/helper" + ext for ext in (".py", ".c", ".h", ".S", ".lean", ".inc", ".ld")]
        new.append("THOUGHT/LAB/_refactor/test_extra.py")
        key = engines.call_generation(files, {})
        files.update(dict.fromkeys(new, "v1"))
        second = engines.source_rules(files)
        for name in new:
            self.assertNotIn(("!/" + name).encode(), first.splitlines())
            self.assertIn(("!/" + name).encode(), second.splitlines())
        self.assertNotEqual(engines.call_generation(files, {}), key)

    def test_private_ignore_preserves_rules_and_protected_mounts(self):
        with patch.object(Path, "resolve", lambda p, **kw: p), patch.object(Path, "is_file", return_value=True), \
             patch.object(Path, "read_bytes", return_value=b"local/*\n!local/main.py"), \
             patch.object(Path, "write_bytes") as rules, patch.object(Path, "write_text") as policy:
            engines.write_call_policy(b"!/local/main.py\n")
        self.assertEqual(rules.call_args.args[0], b"!/local/main.py\nlocal/*\n!local/main.py\n*.md\n*.json\n*.jsonl\n")
        self.assertEqual(json.loads(policy.call_args.args[0]), {"extra_extensions": {}, "ags_symbol_policy": 4})
        with patch.object(Path, "resolve", return_value=Path("/outside")):
            with self.assertRaises(ValueError):
                engines.write_call_policy(b"")
        command = engines.call_command(())
        self.assertEqual(command[command.index("CBM_WORKERS") + 1], "6")
        self.assertEqual(command[command.index("--mode") + 1], "fast")
        mounts = [tuple(command[i+1:i+3]) for i, arg in enumerate(command) if arg == "--ro-bind"]
        self.assertIn(("/dev/null", str(engines.ROOT / "AGENTS.md")), mounts)
        self.assertIn((str(engines.call_ignore_file()), str(engines.ROOT / ".gitignore")), mounts)
        self.assertIn((str(engines.call_policy_file()), "/cbm-config/codebase-memory-mcp/config.json"), mounts)

    def test_retry_uses_fresh_pins_and_only_publishes_success(self):
        inputs = [("old", {}, b"old", {}), ("middle", {}, b"mid", {}),
                  ("new", {"vendor": "pin"}, b"new", {}), ("new", {"vendor": "pin"}, b"new", {})]
        with patch.object(engines, "call_inputs", side_effect=inputs), patch.object(engines.time, "sleep"), \
             patch.object(engines, "call_index", side_effect=[None, {"nodes": 20}]) as run, \
             patch.object(engines, "record") as record:
            engines.refresh_calls(None, {"generation": "published", "retries": 1})
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.args, ({"vendor": "pin"}, b"new"))
        first, last = [c.args[1] for c in record.call_args_list]
        self.assertEqual((first["generation"], first["retries"]), ("published", 2))
        self.assertEqual(last["generation"], "new")
        self.assertNotIn("retries", last)

    def test_busy_tree_and_repeated_aborts_have_bounded_cost(self):
        for keys, attempts in (("abcdef", 1), ("abb", 2)):
            with patch.object(engines, "call_inputs", side_effect=[(k, {}, b"", {}) for k in keys]), \
                 patch.object(engines.time, "sleep"), patch.object(engines, "call_index", return_value=None) as run, \
                 patch.object(engines, "record") as record:
                engines.refresh_calls(None, {"generation": "published"})
            self.assertEqual(run.call_count, attempts)
            self.assertEqual(record.call_args.args[1]["generation"], "published")
            self.assertEqual(record.call_args.args[1]["retries"], attempts)

    def test_catch_up_once_without_sleep_and_keep_first_publication_on_abort(self):
        first = ("one", {}, b"one", {"edit.py": "a"})
        second = ("two", {}, b"two", {"edit.py": "b"})
        for outcome, expected in ((None, "one"), ({"nodes": 30}, "two")):
            with patch.object(engines, "call_inputs", side_effect=[first, second]), \
                 patch.object(engines.time, "sleep") as sleep, \
                 patch.object(engines, "call_index", side_effect=[{"nodes": 20}, outcome]) as run, \
                 patch.object(engines, "record") as record:
                engines.refresh_calls(None, {"generation": "old"})
            sleep.assert_not_called()
            self.assertEqual([c.kwargs["hot"] for c in run.call_args_list], [first[3], second[3]])
            self.assertEqual([c.args[1]["generation"] for c in record.call_args_list], ["one", expected])
            self.assertEqual(record.call_args.args[1]["nodes"], 30 if outcome else 20)

    def test_current_code_skips_native_index(self):
        old = {"generation": "source", "format": engines.index_format("calls")}
        with patch.object(engines, "call_inputs", return_value=("source", {}, b"", {})), \
             patch.object(engines, "call_index") as run, patch.object(engines, "record") as record:
            engines.refresh_calls(None, old)
        run.assert_not_called()
        record.assert_not_called()


class MemorySchedulingTests(unittest.TestCase):
    def test_only_own_service_can_supply_group_peak(self):
        unit = "0::/user.slice/app.slice/ags-graph-index@docs.service\n"
        desktop = "0::/user.slice/app.slice/app-browser.scope\n"
        with patch.object(Path, "read_text", side_effect=[unit, "8388608\n", desktop, unit]), \
             patch("resource.getrusage", return_value=SimpleNamespace(ru_maxrss=128)):
            self.assertEqual(engines.worker_peak("docs"), 8192)
            self.assertEqual(engines.worker_peak("docs"), 128)
            self.assertEqual(engines.worker_peak("semantic"), 128)

    def test_linux_full_stalls_and_missing_telemetry(self):
        psi = "some avg10=90 avg60=50 total=80\nfull avg10=3 avg60=2 total=40\n"
        with patch.object(Path, "read_text", side_effect=[OSError(), psi]):
            self.assertEqual(engines.memory_pressure(), (Path("/proc/pressure/memory"), 40, 3, 2))
        with patch.object(Path, "read_text", side_effect=OSError):
            self.assertIsNone(engines.memory_pressure())
            self.assertFalse(engines.defer_index("calls", {"peak_kib": 500}, None))

    def test_full_stall_requires_new_events_and_a_current_trend(self):
        before = ("user", 10, 3, 2)
        for sample in (before, ("user", 15, 1, 2), ("other", 15, 3, 2), ("user", 15, 0, 0)):
            with patch.object(engines, "memory_pressure", return_value=sample):
                self.assertFalse(engines.defer_index("docs", {}, before))

    def test_measured_headroom_preserves_publication(self):
        old = {"generation": "last", "slot": 0, "peak_kib": 2048}
        with patch.object(engines, "record") as record, \
             patch.object(engines, "memory_pressure", return_value=None), \
             patch.object(Path, "read_text", side_effect=["MemAvailable: 2047 kB", "MemAvailable: 2048 kB"]):
            self.assertTrue(engines.defer_index("semantic", old, None))
            self.assertFalse(engines.defer_index("semantic", old, None))
            record.assert_called_once()
            saved = record.call_args.args[1]
            self.assertTrue(old.items() <= saved.items())
            self.assertIn("pressure", saved)

    def test_metadata_only_refresh_keeps_previous_worker_peak(self):
        # Boundary verification already ran a small Git subprocess.
        with patch.object(engines, "record") as record, \
             patch("resource.getrusage", return_value=SimpleNamespace(ru_maxrss=20)):
            engines.publish("docs", {}, "new", {"peak_kib": 2048}, worker_ran=False)
            self.assertEqual(record.call_args.args[1]["peak_kib"], 2048)

    def test_next_timer_resumes_without_changing_call_index_during_stalls(self):
        # The successful run also samples pressure before its final key check.
        samples = [("user", 10, 1, 2), ("user", 11, 3, 2)] + [("user", 50, 1, 2)] * 3
        with patch.object(engines, "memory_pressure", side_effect=samples), \
             patch.object(engines, "call_inputs", return_value=("fresh", {}, b"", {})), \
             patch.object(engines, "call_index", return_value={"nodes": 5}) as run, \
             patch.object(engines, "record") as record, \
             patch("resource.getrusage", return_value=SimpleNamespace(ru_maxrss=512)):
            engines.refresh_calls(None, {"generation": "old"})
            run.assert_not_called()
            saved = record.call_args.args[1]
            self.assertEqual(saved["generation"], "old")
            self.assertIn("pressure", saved)
            engines.refresh_calls(None, saved)
            run.assert_called_once()
            published = record.call_args.args[1]
            self.assertEqual(published["generation"], "fresh")
            self.assertEqual(published["peak_kib"], 512)
            self.assertNotIn("pressure", published)


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.source = Path("CAPABILITY/TOOLS/consumer.py")
        self.target = self.source.with_name("helper.py")
        self.data = {self.source: b"from helper import walsh\n", self.target: b"def walsh(): return 1\n"}
        self.old = {p: (1, 0, 0, 1, 1) for p in self.data}
        for mock in [
            patch.object(live.graph, "regular", side_effect=lambda p: p in self.data),
            patch.object(Path, "stat", return_value=SimpleNamespace(st_size=24)),
            patch.object(Path, "read_bytes", lambda path: self.data[path.relative_to(live.ROOT)]),
        ]:
            mock.start()
            self.addCleanup(mock.stop)
        live.index(self.db, ("abc", {}, self.old))
        self.paths = str(self.source), str(self.target)
        self.db.execute("UPDATE files SET cbm=1")
        self.db.execute("INSERT INTO edges VALUES(?,?,'calls','indexed',0,'1')", self.paths)

    def kinds(self):
        return {k for k, in self.db.execute("SELECT kind FROM edges WHERE src=? AND dst=?", self.paths)}

    def update(self, stamps):
        return live.index(self.db, ("def", {"pinned": "rev"}, stamps), self.old)

    def test_research_targets_follow_changes_without_creating_dependencies(self):
        path = live.graph.LAB / "CAT_CAS/active/example/README.md"
        self.data[path] = b"Q51 is mentioned\nCORE_TARGET: Q7, Q07 and Q31\n"
        before = {**self.old, path: (1, 1, 1, 1, 1)}
        self.update(before)
        rows = "SELECT question,line FROM research_targets ORDER BY question"
        self.assertEqual(self.db.execute(rows).fetchall(), [(7, 2), (31, 2)])
        self.assertFalse(self.db.execute("SELECT 1 FROM edges WHERE src=?", (str(path),)).fetchone())
        self.data[path] = b"CORE_TARGET: Q34\n"
        after = {**before, path: (1, 2, 2, 1, 1)}
        live.index(self.db, ("ghi", {}, after), before)
        self.assertEqual(self.db.execute(rows).fetchall(), [(34, 1)])
        live.index(self.db, ("jkl", {}, self.old), after)
        self.assertFalse(self.db.execute(rows).fetchall())
        for folder in ("baselines", "archive", "_archive", "fixtures"):
            old = live.graph.LAB / folder / "README.md"
            self.assertFalse(list(live.graph.research_targets(old, "CORE_TARGET: Q31")))

    def test_edit_removes_stale_calls_but_keeps_valid_import(self):
        self.assertEqual(self.kinds(), {"imports", "calls"})
        self.data[self.target] = b"def walsh(): return 3\n"
        self.assertEqual(self.update({**self.old, self.target: (1, 2, 0, 1, 1)}), 1)
        self.assertEqual(self.kinds(), {"imports"})
        self.assertEqual(dict(self.db.execute("SELECT path,cbm FROM files")),
                         {str(self.source): 1, str(self.target): 0})

    def test_symbol_exclusions_retain_reports_and_hashed_evidence(self):
        evidence = cli.research.COMPASS / "studies/cooperation/unknown_geometry/census.json"
        report = evidence.with_name("REPORT.md")
        digest = hashlib.sha256(self.data[self.target]).hexdigest()
        self.data[evidence] = json.dumps({"sources": {"producer": digest}, "counts": [1, 2]}).encode()
        self.data[report] = b"[The census](census.json)\n"
        self.assertIn(evidence.suffix, engines.NON_CODE)
        self.assertIn(report.suffix, engines.NON_CODE)
        self.update({**self.old, evidence: (1, 1, 1, 1, 1), report: (1, 1, 1, 1, 1)})
        row = self.db.execute("SELECT sha,tracked,cbm FROM files WHERE path=?", (str(evidence),)).fetchone()
        self.assertEqual(row, (hashlib.sha256(self.data[evidence]).hexdigest(), 1, 0))
        edges = self.db.execute("SELECT src,dst,kind,basis FROM edges WHERE src=? OR dst=?",
                                (str(evidence), str(evidence))).fetchall()
        self.assertCountEqual(edges, [(str(report), str(evidence), "links", "explicit"),
                                      (str(evidence), str(self.target), "hash_ref", "sha256")])
        self.assertEqual(self.kinds(), {"imports", "calls"})

    def test_tracking_change_retains_calls_and_content_generation(self):
        generation = live.generation(self.db)
        self.update({**self.old, self.target: (1, 0, 0, 1, 0)})
        self.assertEqual(self.kinds(), {"imports", "calls"})
        self.assertEqual(live.generation(self.db), generation)
        self.assertEqual(dict(self.db.execute("SELECT * FROM gitlinks")), {"pinned": "rev"})

    def test_removed_target_invalidates_consumer(self):
        self.update({self.source: self.old[self.source]})
        self.assertFalse(self.kinds())
        self.assertFalse(list(self.db.execute("SELECT * FROM signals WHERE path=?", (str(self.target),))))

    def test_script_arriving_after_protocol_resolves_reference(self):
        protocol = self.target.with_name("PROTOCOL.md")
        script = self.target.with_name("run_trial.py")
        self.data[protocol] = b"python3 run_trial.py\n"
        first = {**self.old, protocol: (1, 1, 1, 1, 1)}
        self.update(first)
        self.data[script] = b"print('trial')\n"
        live.index(self.db, ("ghi", {}, {**first, script: (1, 2, 2, 1, 0)}), first)
        self.assertEqual(self.db.execute("SELECT dst FROM edges WHERE src=? AND kind='reproduces'",
                                         (str(protocol),)).fetchone(), (str(script),))

    def test_qualified_module_added_after_consumer(self):
        src = Path("THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/native_eigen.py")
        dst = Path("THOUGHT/LAB/_lib/native_eigen.py")
        wrong = Path("other/_lib/native_eigen.py")
        self.data[src] = b"from _lib.native_eigen import NativeEigen\n"
        self.data[wrong] = self.data[dst] = b"class NativeEigen: pass\n"
        first = {**self.old, src: (1, 1, 1, 1, 1)}
        self.update(first)
        sql = "SELECT dst FROM edges WHERE kind='imports' AND src=?"
        second = {**first, wrong: (1, 1, 1, 1, 1)}
        live.index(self.db, ("one", {}, second), first)
        self.assertEqual(self.db.execute(sql, (str(src),)).fetchall(), [])
        last = {**second, dst: (1, 1, 1, 1, 1)}
        live.index(self.db, ("two", {}, last), second)
        self.assertEqual(self.db.execute(sql, (str(src),)).fetchall(), [(str(dst),)])
        live.index(self.db, ("three", {}, second), last)
        self.assertEqual(self.db.execute(sql, (str(src),)).fetchall(), [])
        live.index(self.db, ("four", {}, self.old), second)
        self.assertFalse(self.db.execute("SELECT 1 FROM qualified_imports WHERE src=?",
                                         (str(src),)).fetchall())

    def test_unmatched_pin_survives_until_new_target_arrives(self):
        sha = hashlib.sha256(b"future").hexdigest()
        future = self.source.with_name("future.md")
        self.db.execute("INSERT INTO pins VALUES(?,?,?)", (str(self.source), sha, "/input"))
        self.update(self.old)
        query = "SELECT dst FROM edges WHERE kind='hash_ref' AND src=?"
        self.assertEqual(list(self.db.execute(query, (str(self.source),))), [])
        self.data[future] = b"future"
        self.update({**self.old, future: (6, 2, 1, 1, 1)})
        self.assertEqual(list(self.db.execute(query, (str(self.source),))), [(str(future),)])

    def test_unedited_hash_pin_expires_when_target_changes(self):
        sha = self.db.execute("SELECT sha FROM files WHERE path=?", (str(self.target),)).fetchone()[0]
        self.db.execute("INSERT INTO pins VALUES(?,?,?)", (str(self.source), sha, "/input"))
        self.update(self.old)
        self.assertIn("hash_ref", self.kinds())
        self.update(self.old)
        self.assertIn("hash_ref", self.kinds())
        self.data[self.target] = b"def walsh(): return 8\n"
        self.update({**self.old, self.target: (1, 2, 1, 1, 1)})
        self.assertNotIn("hash_ref", self.kinds())

    def test_repeated_pins_survive_deltas_and_expire_individually(self):
        record = live.graph.CAT / "example/receipt.json"
        a, b, other = (record.with_name(n) for n in ("a.md", "b.md", "copy.md"))
        self.data[a] = self.data[b] = self.data[other] = b"same"
        sha = hashlib.sha256(self.data[a]).hexdigest()
        self.data[record] = json.dumps({"files": {a.name: sha, b.name: sha}}).encode()
        first = {**self.old, **{p: (1, 1, 1, 1, 1) for p in (a, b, other, record)}}
        self.update(first)

        def links():
            return list(self.db.execute("SELECT dst,detail FROM edges WHERE kind='hash_ref' ORDER BY dst"))

        pair = [(str(p), "/files/" + p.name) for p in (a, b)]
        self.assertEqual(links(), pair)
        live.index(self.db, ("ghi", {}, first), first)
        self.assertEqual(links(), pair)
        self.data[a] = b"edited"
        changed = {**first, a: (1, 2, 2, 1, 1)}
        live.index(self.db, ("jkl", {}, changed), first)
        self.assertEqual(links(), pair[1:])
        self.assertEqual(self.db.execute("SELECT detail FROM gaps WHERE reason='ambiguous file hash'").fetchall(),
                         [("/files/a.md",)])
        only_b = {p: sig for p, sig in changed.items() if p != other}
        live.index(self.db, ("mno", {}, only_b), changed)
        self.assertEqual(links(), pair[1:])
        only_copy = {p: sig for p, sig in changed.items() if p != b}
        live.index(self.db, ("pqr", {}, only_copy), only_b)
        self.assertFalse(links())
        live.index(self.db, ("stu", {}, self.old), only_copy)
        self.assertFalse(links())
        self.assertFalse(list(self.db.execute("SELECT * FROM pins")))

    def test_inventory_rechecks_unchanged_receipt_and_expires_metadata(self):
        src = live.graph.CAT / "example/EVIDENCE_INVENTORY.json"
        a, b = src.with_name("a.md"), src.with_name("b.md")
        self.data[a] = self.data[b] = b"x" * 24  # Fixture stat() reports 24 bytes.
        rows = [dict(path=p.name, size=len(self.data[p]), sha256=hashlib.sha256(self.data[p]).hexdigest())
                for p in (a, b)]
        self.data[src] = json.dumps(dict(schema_id="CAT_CAS_PHASE6B6_GATE_A_TARGET_NONEXEC_EVIDENCE_INVENTORY_V1",
                                         file_count=2, files=rows)).encode()
        states = {**self.old, **{p: (1, 1, 1, 1, 1) for p in (a, b, src)}}
        self.update(states)
        query = "SELECT dst FROM edges WHERE kind='hash_ref' ORDER BY dst"
        self.assertEqual(list(self.db.execute(query)), [(str(a),), (str(b),)])
        self.data[a] = b"edited"
        changed = {**states, a: (1, 2, 2, 1, 1)}
        live.index(self.db, ("ghi", {}, changed), states)
        self.assertEqual(list(self.db.execute(query)), [(str(b),)])
        self.assertEqual(self.db.execute("SELECT reason FROM gaps").fetchone(), ("receipt input drift",))
        live.index(self.db, ("jkl", {}, self.old), changed)
        self.assertFalse(list(self.db.execute("SELECT * FROM receipt_fields")))
        self.assertFalse(list(self.db.execute(query)))

    def test_draft_enters_changed_graph(self):
        new = Path("THOUGHT/LAB/CAT_CAS/demo/test_bridge.py")
        self.data[new] = b"def bridge(x): return x ^ 1\n"
        self.update({**self.old, new: (1, 0, 0, 1, 0)})
        self.assertEqual(self.db.execute("SELECT tracked FROM files WHERE path=?", (str(new),)).fetchone(), (0,))
        self.assertIn(("xor",), self.db.execute("SELECT name FROM signals WHERE path=?", (str(new),)).fetchall())

    def test_no_half_published_snapshot(self):
        with patch.object(live.graph, "regular", return_value=False):
            with self.assertRaisesRegex(ValueError, "Inventory changed"):
                self.update({**self.old, self.target: (1, 1, 0, 1, 1)})

    def test_failed_boundary_check_rolls_back_every_change(self):
        self.db.commit()
        generation = live.generation(self.db)
        with patch.object(live, "boundary", side_effect=ValueError("unmounted")):
            with self.assertRaisesRegex(ValueError, "unmounted"):
                live.write_snapshot(self.db, ("def", {}, {self.source: self.old[self.source]}),
                                    self.old, "", False)
        self.assertEqual(live.generation(self.db), generation)
        self.assertEqual(self.kinds(), {"imports", "calls"})
        self.assertFalse(self.db.in_transaction)

    def test_refresh_skips_unchanged_and_sees_new_head(self):
        self.db.commit()
        original = dict(self.db.execute("SELECT * FROM meta"))
        with patch.object(live, "boundary") as check, patch.object(live, "db_token", return_value=""), \
             patch.object(live, "index", side_effect=AssertionError("redundant scan")), \
             patch.object(live, "inventory", return_value=("abc", {}, self.old)) as inventory:
            self.assertFalse(live.refresh(self.db))
            inventory.return_value = ("def", {}, self.old)
            check.side_effect = ValueError("wrong checkout")
            with self.assertRaisesRegex(ValueError, "wrong checkout"):
                live.refresh(self.db)
            self.assertEqual(dict(self.db.execute("SELECT * FROM meta")), original)
            check.side_effect = None
            self.assertTrue(live.refresh(self.db))
            result = dict(self.db.execute("SELECT * FROM meta"))
            self.assertEqual(result, dict(original, head="def", updated=result["updated"]))

    def test_head_change_cannot_hide_invalidations(self):
        self.db.commit()
        removed = {self.source: self.old[self.source]}
        for token, links, stamps in [("new", {}, self.old), ("", {"module": "rev"}, self.old),
                                     ("", {}, removed)]:
            with self.subTest(token=token, links=links, size=len(stamps)), \
                 patch.object(live, "inventory", return_value=("def", links, stamps)), \
                 patch.object(live, "db_token", return_value=token), \
                 patch.object(live, "write_snapshot", return_value=0) as write:
                live.refresh(self.db)
                write.assert_called_once_with(self.db, ("def", links, stamps), self.old, token, bool(token))

    def test_head_change_cannot_postpone_due_rebuild(self):
        self.db.execute("UPDATE meta SET value='0' WHERE key IN ('full','full_generation')")
        self.db.commit()
        with patch.object(live, "inventory", return_value=("def", {}, self.old)), \
             patch.object(live, "db_token", return_value=""), patch.object(live, "boundary"), \
             patch.object(live, "index", wraps=live.index) as scan:
            live.refresh(self.db)
            self.assertEqual(scan.call_args.args[2], {})

    def add_guides(self, files):
        """Use the real index and digest checks with in-memory file contents."""
        self.data.update({Path(p): text.encode() for p, text in files.items()})
        for mock in [
            patch.object(Path, "read_text", lambda p: p.read_bytes().decode()),
            patch.object(live.graph, "digest", lambda p: hashlib.sha256(self.data[p]).hexdigest()),
            patch.object(engines, "sem_run", side_effect=AssertionError("unexpected semantic lookup")),
            patch.object(engines, "docs_run", side_effect=AssertionError("unexpected document lookup")),
        ]:
            mock.start()
            self.addCleanup(mock.stop)
        self.update({p: (1, 0, 0, 1, 1) for p in self.data})

    def test_formula_current_row_precedes_prior_evidence_even_during_refresh(self):
        base = "THOUGHT/LAB/FORMULA/"
        active = base + "active/v2_3/"
        index = active + "INDEX.md"
        prior = base + "baselines/v2_2/q34_platonic/VERDICT.md"
        verdict = active + "q07_multiscale/VERDICT.md"
        self.add_guides({
            index: "| Q34 | x | y | OPEN | - | 0 | - | 0 | q34_platonic |\n"
                   "| Q7 | topic | VERIFIED | 1 | 1 | 2 | 3 | q07_multiscale |\n",
            prior: "PARTIALLY_VERIFIED", verdict: "VERIFIED",
        })
        self.assertEqual(list(cli.search(self.db, "find", "Q34", 3)),
                         [index + ":1 \u00b7 Q34 OPEN", prior])
        self.assertEqual(list(cli.search(self.db, "docs", "formula q07", 2)),
                         [index + ":2 \u00b7 Q7 VERIFIED", verdict])
        self.data[Path(index)] = b"new verdict"
        self.assertIn("unavailable", next(cli.search(self.db, "find", "Q34", 1)))

    def test_family_overview_and_absorbed_guides(self):
        base = "THOUGHT/LAB/EIGEN_HOLO/"
        buddy, holo = base + "eigen_buddy/", base + "holo/"
        aliases = "THOUGHT/LAB/_refactor/path_aliases.json"
        alignment = buddy + "docs/ALIGNMENT_README.md"
        compression = holo + "compression/docs/README.md"
        self.add_guides({
            aliases: '{"EIGEN_ALIGNMENT":"EIGEN_HOLO/eigen_buddy/alignment",'
                     '"TINY_COMPRESS":"EIGEN_HOLO/holo/compression"}',
            base + "README.md": "family",
            buddy + "PROJECT_CARD.json": '{"front_door":"README.md"}',
            holo + "PROJECT_CARD.json": '{"front_door":"README.md"}',
            buddy + "README.md": "buddy", holo + "README.md": "holo",
            alignment: "alignment", compression: "compression",
        })
        guides = [p + "README.md" for p in (base, buddy, holo)]
        self.assertEqual(list(cli.search(self.db, "find", "eigen holo", 4)), guides)
        self.assertEqual(list(cli.search(self.db, "docs", "EIGEN_ALIGNMENT", 1)), [alignment])
        self.assertEqual(list(cli.search(self.db, "find", "TINY_COMPRESS", 1)), [compression])
        self.data[Path(guides[0])] = b"edited"
        self.assertEqual(list(cli.navigation(self.db, "EIGEN_HOLO")), guides[1:])

    def test_most_specific_move_and_current_file_win(self):
        lab = "THOUGHT/LAB/"
        aliases = lab + "_refactor/path_aliases.json"
        current = lab + "OLD/keep.py"
        moved = lab + "OTHER/tool.py"
        self.add_guides({
            aliases: '{"OLD":"NEW","THOUGHT/DEPRECATED/OLD/sub":"THOUGHT/LAB/OTHER"}',
            current: "original", lab + "NEW/keep.py": "different", moved: "script",
        })
        self.assertEqual(list(cli.search(self.db, "find", r"OLD\sub\tool.py", 1)), [moved])
        self.assertEqual(list(cli.navigation(self.db, "OLD/keep.py")), [current])
        for name in ("../OLD/keep.py", "/OLD/keep.py", "AGENTS.md", "OLD/sub/tool.py"):
            self.assertFalse(list(cli.navigation(self.db, name, docs=True)))
        self.data[Path(aliases)] = b"changed"
        self.assertFalse(list(cli.navigation(self.db, "OLD/sub/tool.py")))

    def test_cat_moves_use_current_tables_and_return_live_paths(self):
        cat = "THOUGHT/LAB/CAT_CAS/"
        ledger = cat + "control/path_aliases.json"
        redirects = cat + "_lib/family10h_schedule_aliases.json"
        guide = cat + "active/current/README.md"
        shared = cat + "data/shared.tsv"
        self.add_guides({
            ledger: json.dumps({"old": "middle", "middle": "active/current",
                                "trial/table.tsv": "data/copy.tsv"}),
            redirects: json.dumps({"data/copy.tsv": "data/shared.tsv"}),
            guide: "current", shared: "input",
        })
        for prefix in ("", "CAT_CAS/", cat):
            self.assertEqual(list(cli.navigation(self.db, prefix + "old/README.md", docs=True)), [guide])
            self.assertEqual(cli.query_path(self.db, prefix + "trial/table.tsv"), shared)
        self.assertEqual(cli.query_path(self.db, "CAT_CAS/old"), cat + "active/current")
        self.assertFalse(list(cli.navigation(self.db, "CAT_CAS/older/README.md")))
        self.data[Path(redirects)] = b"{}"
        self.assertFalse(list(cli.navigation(self.db, "CAT_CAS/trial/table.tsv")))
        self.data[Path(guide)] = b"edited"
        self.assertFalse(list(cli.navigation(self.db, "CAT_CAS/old/README.md")))
        self.data[Path(ledger)] = b"{}"
        self.assertEqual(cli.query_path(self.db, "CAT_CAS/old"), "CAT_CAS/old")

    def test_current_file_blocks_archive_even_during_refresh(self):
        lab = "THOUGHT/LAB/"
        current = lab + "project/HANDOFF.md"
        self.add_guides({
            lab + "_refactor/path_aliases.json": json.dumps({
                "old": "project", "project/HANDOFF.md": "history/HANDOFF.md"}),
            current: "today", lab + "history/HANDOFF.md": "yesterday",
        })
        self.assertEqual(list(cli.navigation(self.db, "old/HANDOFF.md")), [current])
        self.assertEqual(list(cli.navigation(self.db, "old/handoff.md")), [current])
        self.assertEqual(list(cli.navigation(self.db, "PROJECT/handoff.md")), [current])
        self.data[Path(current)] = b"updated"
        self.assertFalse(list(cli.navigation(self.db, "old/HANDOFF.md")))
        self.assertFalse(list(cli.navigation(self.db, "old/handoff.md")))

    def test_project_guides_and_ambiguous_active_names(self):
        project = "THOUGHT/LAB/AGENTS/cat_chat/"
        card, guide = project + "PROJECT_CARD.json", project + "START.md"
        root = "THOUGHT/LAB/CAT_CAS/active/"
        shared = [root + name + "/shared/README.md" for name in ("one", "two")]
        compass = root + "birth_of_a_compass/README.md"
        self.add_guides({card: '{"front_door":"START.md"}', guide: "start", compass: "current",
                         shared[0]: "one", shared[1]: "two", "LAW/CONTEXT/README.md": "rules"})
        for term, mode, limit, expected in [
            ("cat chat", "find", 2, [guide, card]), ("cat-chat", "find", 1, [guide]),
            ("AGENTS", "find", 3, [guide]), ("cat_chat", "docs", 3, [guide]),
            ("shared", "docs", 3, shared), ("Compass", "find", 1, [compass]),
            ("CONTEXT", "find", 3, ["LAW/CONTEXT/README.md"]),
        ]:
            self.assertEqual(list(cli.search(self.db, mode, term, limit)), expected, term)
        self.assertFalse(list(cli.navigation(self.db, "context")))

    def test_stale_search_hit_rejected(self):
        with patch.object(engines, "read_state", return_value={"semantic": {"slot": 0}}), \
             patch.object(engines, "sem_run", return_value=[[str(self.target), 1, "wrong"]]):
            self.assertEqual(list(cli.search(self.db, "find", "topic", 2)), [])

    def test_documents_fallback_also_checks_hashes(self):
        sha = self.db.execute("SELECT sha FROM files WHERE path=?", (str(self.source),)).fetchone()[0]
        with patch.object(engines, "docs_run", side_effect=PermissionError), \
             patch.object(engines, "lexical", return_value=[(str(self.target), "old"), (str(self.source), sha)]), \
             patch.object(live.graph, "digest", return_value=sha):
            self.assertEqual(list(cli.search(self.db, "docs", "test", 3)), [str(self.source)])

    def test_automatic_vault_missing_falls_back_but_explicit_request_fails(self):
        args = SimpleNamespace(command="discover", term="CAT_CAS", against=None, to=None,
                               limit=3, kind=None, no_vault=False, vault=False, include_reviewed=True)
        with cli.ExitStack() as stack, patch.object(cli, "vault_view", side_effect=OSError) as load, \
             patch.object(cli.graph, "suggestions", return_value=[]) as suggest:
            self.assertFalse(list(cli.query(args, self.db, stack)))
            self.assertFalse(suggest.call_args.kwargs["vault_slot"])
            args.no_vault = True
            self.assertFalse(list(cli.query(args, self.db, stack)))
            load.assert_called_once()
            args.no_vault, args.vault = False, True
            with self.assertRaisesRegex(ValueError, "vault"):
                list(cli.query(args, self.db, stack))

    def test_review_needs_receipt_and_both_current_endpoints(self):
        with patch.object(cli, "valid", return_value=True):
            self.assertGreaterEqual(len(cli.reviewed_pairs(self.db)), 4)
        with patch.object(cli, "valid", side_effect=lambda db, p, sha: "/_refactor/" not in p):
            self.assertFalse(cli.reviewed_pairs(self.db))

    def test_unknown_engine_rejected_before_lock(self):
        with self.assertRaises(ValueError):
            engines.refresh("../wrong")

    def test_only_explicitly_preserved_index_can_defer(self):
        result = SimpleNamespace(returncode=1, stdout=b"", stderr=b'{"status":"aborted_previous_preserved"}')
        with patch.object(engines, "run_calls", return_value=result), \
             patch.object(engines, "write_call_policy"), \
             patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_dir", return_value=False):
            self.assertIsNone(engines.call_index({}, b"", deadline=1900))
            result.stderr = b"engine error"
            with self.assertRaises(RuntimeError):
                engines.call_index({}, b"", deadline=1900)


class WorkerHealth(unittest.TestCase):
    def test_pin_drift_before_timer(self):
        with patch.object(Path, "read_text", return_value="old"), \
             patch.object(cli.install_graph, "runner_check", return_value="new"), \
             patch.object(cli.subprocess, "check_output") as run:
            self.assertIn("pins differ", cli.worker_health())
            run.assert_not_called()

    def test_oneshots_idle_failures_and_stopped_timers(self):
        def show(cmd, **kwargs):
            return "\n\n".join(f"Id={u}\nActiveState={states.get(u, 'active')}" for u in cmd[5:])
        service = "ags-graph-index@docs.service"
        timer = "ags-graph-index@calls.timer"
        states = {service: "inactive"}
        with patch.object(Path, "read_text", return_value="ok"), \
             patch.object(cli.install_graph, "runner_check", return_value="ok"), \
             patch.object(cli.subprocess, "check_output", side_effect=show):
            self.assertFalse(cli.worker_health())
            states.update({service: "failed", timer: "inactive"})
            self.assertIn(service + " failed", cli.worker_health())
            self.assertIn(timer + " inactive", cli.worker_health())


class RefreshReporting(unittest.TestCase):
    def test_preserved_publications_are_not_memory_deferrals(self):
        state = dict(updated=60, deferred=90, pressure="active memory stalls", retries=4)
        text = cli.index_status("calls", state, "new", set(), "", 300)
        self.assertIn("published 4m ago", text)
        self.assertIn("last delay: memory stalls", text)
        self.assertIn("prior index retained 4 times", text)
        self.assertIn("retry scheduled", text)
        self.assertNotIn("active memory stalls", text)

    def test_running_and_failed_timers_do_not_promise_retries(self):
        state = dict(deferred=30)
        running = {"ags-graph-index@semantic.service"}
        text = cli.index_status("semantic", state, "new", running, "", 100)
        self.assertIn("refresh running", text)
        self.assertNotIn("retry scheduled", text)
        self.assertNotIn("retry scheduled", cli.index_status("calls", state, "new", running, "failed", 100))

    def test_synced_worker_does_not_display_old_delays(self):
        state = dict(generation="same", format=engines.index_format("docs"), deferred=20)
        self.assertEqual(cli.index_status("docs", state, "same", set(), "", 100), "synced")


class CallTimeoutTests(unittest.TestCase):
    def test_only_own_full_io_counts(self):
        unit = "0::/user.slice/app.slice/ags-graph-index@calls.service\n"
        psi = "some avg10=90 total=1000\nfull avg10=3 total=40\n"
        with patch.object(Path, "read_text", side_effect=[unit, psi, unit, "some total=4",
                                                          "0::/user.slice/app.scope", OSError()]):
            self.assertEqual(engines.call_io_stalls(), 40)
            for _ in range(3):
                self.assertIsNone(engines.call_io_stalls())

    def test_stall_credit_resumes_same_worker_and_caps_retry(self):
        timeout = engines.subprocess.TimeoutExpired(["worker"], 900)
        for end, deadline, expected in [(40100000, 1900, 40), (900100000, 925, 25),
                                         (950100000, 1900, 900)]:
            with patch.object(engines, "call_io_stalls", side_effect=[100000, end]), \
                 patch.object(engines.time, "monotonic", return_value=900), \
                 patch.object(engines.subprocess, "Popen") as launch:
                proc = launch.return_value.__enter__.return_value
                proc.communicate.side_effect = [timeout, (b"complete", b"")]
                self.assertEqual(engines.run_calls(["worker"], deadline).stdout, b"complete")
                launch.assert_called_once()
                proc.kill.assert_not_called()
                self.assertEqual([c.kwargs["timeout"] for c in proc.communicate.call_args_list],
                                 [900, expected])

    def test_timeout_fails_closed_on_missing_reset_or_exhausted_credit(self):
        for pair, calls in [((None, 2), 1), ((2, None), 1), ((3, 2), 1), ((3, 3), 1),
                            ((1, 5000001), 2)]:
            with patch.object(engines, "call_io_stalls", side_effect=pair), \
                 patch.object(engines.subprocess, "Popen") as launch:
                proc = launch.return_value.__enter__.return_value
                proc.communicate.side_effect = engines.subprocess.TimeoutExpired(["worker"], 900)
                with self.assertRaises(engines.subprocess.TimeoutExpired):
                    engines.run_calls(["worker"], engines.time.monotonic() + 1900)
                self.assertEqual(proc.communicate.call_count, calls)
                proc.kill.assert_called_once()


class DocumentRaceTests(unittest.TestCase):
    def test_immediate_retry_discards_partial_batch_and_matches_clean_scan(self):
        data = b"revised" + b"x" * 4000
        pin = hashlib.sha256(data).hexdigest()
        fresh = {"note.md": pin, "AGENTS.md": "skip", "code.py": "skip"}
        with patch.object(engines, "document_paths", side_effect=lambda paths: paths), \
             patch.object(Path, "read_bytes", side_effect=[b"", data, data, data]), \
             patch.object(engines, "watcher_advanced", return_value=True), \
             patch.object(engines, "snapshot", return_value=("new", fresh, {})) as snapshot, \
             patch.object(engines.time, "sleep") as sleep:
            stale = {"gone.md": hashlib.sha256(b"").hexdigest(), "note.md": "old"}
            result = engines.document_batch(None, "before", stale, {}, {})
            key = engines.document_generation(fresh)
            self.assertEqual(result, engines.document_batch(None, key, fresh, {}, {}))
            self.assertEqual(result, (key, {"note.md": pin},
                                      [("note.md", pin, "note\n" + data[:3000].decode())]))
            sleep.assert_not_called()
            snapshot.assert_called_once()

    def test_watcher_lag_and_disappearance(self):
        files = {"doc.md": "old"}
        with patch.object(engines, "document_paths", side_effect=lambda paths: paths), \
             patch.object(Path, "read_bytes", side_effect=FileNotFoundError(2, "gone", engines.ROOT / "doc.md")), \
             patch.object(engines, "snapshot", return_value=("new", {}, {})), \
             patch.object(engines, "watcher_advanced", return_value=True) as wait:
            self.assertEqual(engines.document_batch(None, "old", files, {}, {}),
                             (engines.document_generation({}), {}, []))
            wait.assert_called_once_with(None, "doc.md", "old")

    def test_unrelated_update_does_not_mask_conflict_or_bypass_checks(self):
        with patch.object(engines, "document_paths", side_effect=lambda paths: paths), \
             patch.object(Path, "read_bytes", return_value=b"different") as read, \
             patch.object(engines, "snapshot") as snapshot, \
             patch.object(engines, "watcher_advanced", return_value=False) as wait:
            self.assertIsNone(engines.document_batch(None, "old", {"a.md": "old"}, {}, {}))
            wait.assert_called_once_with(None, "a.md", "old")
            snapshot.assert_not_called()
            read.assert_called_once()
        for error in (ValueError("Linked input directory"), PermissionError()):
            with patch.object(engines, "document_paths", side_effect=error), \
                 self.assertRaises(type(error)):
                engines.document_batch(None, "old", {"a.md": "old"}, {}, {})


class NativeReadTests(unittest.TestCase):
    def test_mapping_is_limited_to_regular_files_and_fails_back(self):
        from unittest.mock import Mock
        db = Mock()
        path = Mock()
        path.lstat.return_value = SimpleNamespace(st_mode=stat.S_IFLNK, st_size=80)
        live.map_native_reads(db, path)
        db.execute.assert_not_called()
        path.lstat.side_effect = FileNotFoundError()
        live.map_native_reads(db, path)
        db.execute.assert_not_called()
        path.lstat.side_effect = None
        path.lstat.return_value = SimpleNamespace(st_mode=stat.S_IFREG, st_size=800000000)
        db.execute.side_effect = sqlite3.OperationalError("unsupported")
        live.map_native_reads(db, path)
        db.execute.assert_called_once_with("PRAGMA main.mmap_size=800000000")
        db.execute.side_effect = sqlite3.DatabaseError("malformed")
        with self.assertRaises(sqlite3.DatabaseError):
            live.map_native_reads(db, path)


def test_native_read_only_snapshot_survives_atomic_replacement(tmp_path):
    from contextlib import closing
    first, next_db = tmp_path / "current.db", tmp_path / "next.db"
    for path, value in ((first, "old"), (next_db, "new")):
        with closing(sqlite3.connect(path)) as writer, writer:
            writer.execute("CREATE TABLE nodes(name)")
            writer.execute("INSERT INTO nodes VALUES(?)", (value,))
    with closing(live.graph.readonly(first)) as db:
        live.map_native_reads(db, first)
        assert db.execute("SELECT * FROM nodes").fetchall() == [("old",)]
        first.rename(tmp_path / "prior.db")
        next_db.rename(first)
        assert db.execute("SELECT * FROM nodes").fetchall() == [("old",)]
        with unittest.TestCase().assertRaises(sqlite3.OperationalError):
            db.execute("INSERT INTO nodes VALUES('bad')")
    with closing(live.graph.readonly(first)) as db:
        live.map_native_reads(db, first)
        assert db.execute("SELECT * FROM nodes").fetchall() == [("new",)]
