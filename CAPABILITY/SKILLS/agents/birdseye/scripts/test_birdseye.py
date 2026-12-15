"""Offline checks. Set AGS_LAB_SCRATCH to a disk-backed test directory."""
import contextlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import ask
import evidence
import graph_rank
import overview
import pack
import retrieval


class Birdseye(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = pack.scratch(os.environ["AGS_LAB_SCRATCH"])

    def setUp(self):
        folder = Path(tempfile.mkdtemp(dir=self.work))
        self.writer = pack.GuardedWriter.for_directory(folder)
        self.root = folder / "input"
        self.out = folder / "out"
        self.writer.mkdir_auto(self.root, exist_ok=False)
        self.enterContext(contextlib.chdir(self.root))
        files = {"a.md": "Intro 🐦", "b.md": "Intro 🐦", "main.py": "pass",
                 "old/data.md": "history", "credentials.json": "filtered",
                 "leak.py": "api_" + "key = " + "x"*20, "binary.txt": "\0"}
        for name, text in files.items():
            path = self.root / name
            self.writer.mkdir_auto(path.parent)
            self.writer.write_auto(path, text)
        (self.root / "link.md").symlink_to("a.md")
        self.writer.write_auto(self.root / "draft.md", "local draft")
        names = "\0".join([*files, "link.md"]).encode()
        self.enterContext(patch.object(pack, "git", lambda r, op, *a: b"1"*40 if op == "rev-parse" else names))
        self.enterContext(patch.object(pack, "token_counter", return_value=("bytes", lambda t: len(t.encode()))))
        self.enterContext(patch.object(ask, "shutil")).which.return_value = "opencode"
        self.preflight = self.enterContext(patch.object(ask, "preflight"))
        self.enterContext(patch.object(ask, "verify_session"))
        self.calls = []
        self.tokens = {}

        def fake(cmd, folder, env, prompt, run, writer):
            self.calls.append(cmd)
            sid = ("ses_" + str(len(self.calls)) if "--session" not in cmd or "--fork" in cmd
                   else cmd[cmd.index("--session") + 1])
            writer.write_auto(run / "session-id.txt", sid)
            event = {"type": "step_finish", "sessionID": sid,
                     "part": {"reason": "stop", "tokens": self.tokens}}
            writer.write_auto(run / "events.jsonl", json.dumps(event) + "\n")
            return sid, "test answer", ask.token_counts(self.tokens)

        self.enterContext(patch.object(ask, "stream", fake))
        self.m = pack.build(self.root, self.out, ["."], [], 5000)

    def send(self, *args):
        return ask.ask(self.out, *args, send=self.m["id"])

    def test_shared_run_without_codex(self):
        fixture = Path(__file__).resolve().parents[1] / "fixtures/cache_usage.json"
        samples = json.loads(fixture.read_text())
        with patch.dict(os.environ, CODEX_THREAD_ID="", AGS_LAB_SCRATCH=""), \
                patch.object(pack.shutil, "which", return_value=None):
            first = pack.destination(None, self.root)
            self.assertEqual(first.parent, pack.RUNS)
            self.assertNotEqual(first, pack.destination(None, self.root))
            self.assertFalse(pack.eligible("LAW/CONTRACTS/_runs/birdseye/x/PACK_PART1.md"))
            self.assertEqual(pack.payloads(), {pack.RUNS})
            with self.assertRaises(ValueError):
                pack.scratch(self.work)
            with patch.object(pack, "RUNS", self.root / "LAW/CONTRACTS/_runs/birdseye"):
                self.out = pack.RUNS / first.name
                self.m = pack.build(self.root, self.out, ["."], [], 5000)
                self.assertEqual(pack.check(self.out)["id"], self.m["id"])
        self.tokens = samples["prime"]
        self.send("prime")
        for name in ("research", "architecture"):
            self.tokens = samples[name]
            self.send("fork", name, "Evidence?")
        self.tokens = samples["resume"]
        self.send("resume", "research", "Follow-up?")
        self.assertEqual(ask.usage_report(self.out)["forks_cached_pct"], samples["forks_cached_pct"])

    def test_mount_and_storage_guards(self):
        with patch.object(pack.subprocess, "check_output", return_value="tmpfs"):
            with self.assertRaisesRegex(ValueError, "disk-backed"):
                pack.scratch(pack.RUNS / "future")
        with patch.object(pack, "RUNS", self.out.parent):
            with self.assertRaisesRegex(ValueError, "symlinks"):
                pack.scratch(self.root / "link.md")
        with patch.object(pack.subprocess, "check_output", return_value="ext4"), \
                patch.object(pack.subprocess, "run") as git_check:
            git_check.return_value.returncode = 1
            with self.assertRaisesRegex(ValueError, "Git ignored"):
                pack.destination(None, self.root)
        with patch.dict(os.environ, CODEX_THREAD_ID="test", AGS_LAB_SCRATCH=str(self.work)), \
                patch.object(pack.shutil, "which", return_value=None):
            with self.assertRaises(ValueError):
                pack.scratch(self.work)

    def test_lab_scope_after_relocation(self):
        lab = pack.REPO / "THOUGHT/LAB"
        with contextlib.chdir(lab):
            pack.check_scope(lab / "EIGEN_HOLO")
            with self.assertRaisesRegex(ValueError, "Lab root"):
                pack.check_scope(pack.REPO)
        with contextlib.chdir(pack.REPO):
            pack.check_scope(pack.REPO)
            with self.assertRaisesRegex(ValueError, "run outputs"):
                pack.check_scope(pack.RUNS)

    def test_scope_filter_and_alias(self):
        self.assertEqual(set(self.m["included"]), {"a.md", "b.md", "main.py", "old/data.md"})
        self.assertEqual(self.m["included"]["b.md"], {"same_as": "a.md"})
        draft = pack.build(self.root, self.out.parent / "draft", [], ["draft.md"], 1000)
        self.assertEqual(draft["included"], {"draft.md": "full"})

    def test_byte_boundaries(self):
        self.assertEqual(list(pack.split_parts(["🐦", "abc", "d"], 4)), ["🐦".encode(), b"abcd"])
        with self.assertRaises(ValueError):
            list(pack.split_parts(["🐦"], 3))

    def test_drift_and_integrity(self):
        self.writer.write_auto(self.root / "a.md", "changed")
        with self.assertRaisesRegex(ValueError, "Stale"):
            pack.check(self.out)
        pack.check(self.out, live=False)
        self.writer.write_auto(self.out / "PACK_PART1.md", "changed")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            pack.check(self.out, live=False)

    def test_local_preview_and_review_gate(self):
        self.assertFalse(ask.ask(self.out, "prime")["sent"])
        with self.assertRaises(ValueError):
            ask.ask(self.out, "prime", send="wrong")
        self.preflight.assert_not_called()

    def test_benchmark_is_receipts_only_even_for_snapshot(self):
        self.send("prime")
        self.send("fork", "neo-qtape", "benchmark question")
        with patch.dict(pack.RETIRED, {self.m["id"]: "cache benchmark"}):
            self.assertTrue(ask.sessions(self.out)["retired"])
            self.assertEqual(len(ask.usage_report(self.out)["turns"]), 2)
            for action in ("prime", "fork", "resume"):
                with self.assertRaisesRegex(ValueError, "Retired"):
                    ask.ask(self.out, action, "neo-qtape", "test", send=self.m["id"], snapshot=action != "prime")
            self.assertEqual(len(self.calls), 2)

    def test_ags_excludes_lab_before_reading_objects(self):
        names = ["CAPABILITY/a.py", "THOUGHT/LAB/leak.py", "THOUGHT/LAB2/other.py"]
        entries = "".join(f"100644 blob {'a'*40} 4\t{n}\0" for n in names)
        with patch.object(pack, "REPO", self.root), patch.object(pack, "git", return_value=entries.encode()):
            self.assertEqual(set(overview.tree(self.root, "HEAD", "ags")), {names[0], names[2]})
            with self.assertRaisesRegex(ValueError, "project root"):
                overview.tree(self.root, "HEAD", "lab")
        self.assertEqual(overview.classify("INBOX/12-14_LAB_REPORT.md", "100644", 3, "ags")[0], "omit")
        with patch.object(pack, "REPO", self.root), patch.object(pack, "git", return_value=b"main.py\0THOUGHT/LAB/leak.py\0"):
            records, excluded = pack.inventory(self.root, ["."], [])
            self.assertEqual(list(records), ["main.py"])
            self.assertEqual(excluded, {"separate Lab scope": 1})
            with self.assertRaisesRegex(ValueError, "filtered"):
                pack.inventory(self.root, [], ["THOUGHT/LAB/leak.py"])

    def test_public_controls_and_restricted_inputs(self):
        for name in [*pack.HOOKS, *pack.RECEIPTS, ".github/workflows/contracts.yml"]:
            self.assertTrue(pack.eligible(name), name)
        for name in (".github/workflows/.private.yml", ".env", "tokens.json", "data/holdout.json",
                     "blind247.py", "AGENTS.md", "CAT_CAS/SAVANT_PACK/dump.md", "_runs/old.py"):
            self.assertEqual(overview.classify(name, "100644", 9, "lab")[0], "omit", name)
        self.assertEqual(overview.classify("foo.py", "120000", 9, "lab")[0], "omit")
        self.assertEqual(overview.classify("results.json", "100644", 9, "lab")[0], "evidence")

    def test_locator_prioritizes_engine_and_keeps_line_numbers(self):
        row = overview.Entry("abc", 432, "code")
        source = ("from EIGEN_HOLO.holo import tools\ndef setup(): pass\ndef helper(): pass\n"
                  "def catalytic_infer():\n    return 1\n# /home/owner/file\n")
        overview.describe(row, "catalytic_inference.py", source)
        self.assertIn(":4+1\ndef catalytic_infer", evidence.block(row.lines, row.intro))
        self.assertEqual(row.withheld, {6})
        self.assertNotIn("/home/owner", row.hint)
        self.assertTrue(row.hint.startswith("catalytic_infer@4"))
        self.assertIn("import=EIGEN_HOLO.holo@1", row.hint)

    def test_overview_selection_review_budget_and_drift(self):
        dest = self.out.parent / "runs/birdseye/candidate"
        listing = {"main.py": ("100644", "a"*40, 18)}
        row = overview.Entry("a"*40, 18, "code", form="locator", hint="infer@1", lines=["def infer(): pass"], intro={1})
        self.enterContext(patch.object(pack, "REPO", self.root))
        for mod in (pack, ask):
            self.enterContext(patch.object(mod, "RUNS", dest.parent))
        self.enterContext(patch.object(overview, "tree", return_value=listing))
        self.enterContext(patch.object(overview, "collect", return_value={"main.py": row}))
        stats = dict(head="1"*40, matched=1, eligible=1, connected=0, relationships=0,
                     cross_area=0, live_edges=0, supplemental=0, by_basis={})
        self.enterContext(patch.object(graph_rank, "read_graph", return_value=([], stats)))
        self.enterContext(patch.object(evidence, "read_units", return_value=1))
        self.assertEqual(ask.packs(self.root), [])
        with self.assertRaisesRegex(ValueError, "exceed budget"):
            overview.build_map(self.root, dest, "ags", 1)
        with self.assertRaisesRegex(ValueError, "query space"):
            overview.build_map(self.root, dest, "ags", overview.MAX_MAP + 1)
        self.assertFalse(dest.exists())
        m = overview.build_map(self.root, dest, "ags", compare=True)
        self.assertEqual(set(m["graph"]["comparison"]), {"density", "breadth", "connections"})
        overview.select(dest, m)
        self.assertEqual(ask.locate("ags"), dest)
        overview_row, = ask.packs(self.root)
        self.assertIsNone(overview_row["base"])
        self.assertTrue(overview_row["current"])
        self.assertFalse(ask.ask(dest, "prime")["sent"])
        self.assertEqual(retrieval.Search(dest).query("infer"), ["main.py"])
        with patch.object(overview, "tree", return_value={}):
            self.assertFalse(ask.packs(self.root)[0]["current"])
            with self.assertRaisesRegex(ValueError, "paths changed"):
                ask.ask(dest, "prime", send=m["id"])
            with self.assertRaisesRegex(ValueError, "recorded commit"):
                ask.ask(dest, "prime", at_commit=m["head"])
        with self.assertRaisesRegex(ValueError, "full reviewed"):
            ask.ask(dest, "prime", at_commit=m["head"][:8])
        with patch.object(overview, "tree", side_effect=[listing, {}]):
            preview = ask.ask(dest, "prime", at_commit=m["head"])
            self.assertEqual(preview["changed_paths"], 1)
            self.assertTrue(preview["historical"])
            self.assertFalse(preview["sent"])
        with self.assertRaisesRegex(ValueError, "exact reviewed pack ID"):
            ask.ask(dest, "prime", at_commit=m["head"], send="wrong")
        self.preflight.assert_not_called()
        for action, name, question in (("prime", "", ""), ("fork", "audit", "Where?"),
                                       ("resume", "audit", "Since then?")):
            result = ask.ask(dest, action, name, question, send=m["id"])
            self.assertEqual(result["head"], m["head"])
            directory = dest / "forks" / name if name else dest
            turn = directory / f"turn-{result['turn']:04}"
            self.assertIn("evidence stops at Git commit " + m["head"], (turn / "question.txt").read_text())
            self.assertEqual(json.loads((turn / "receipt.json").read_text())["head"], m["head"])
        self.assertEqual(ask.sessions(dest)["head"], m["head"])
        self.writer.write_auto(dest / "COVERAGE.tsv", "altered report")
        with self.assertRaisesRegex(ValueError, "COVERAGE.tsv"):
            ask.locate("ags")

    def test_pinned_base_requires_committed_map_and_separate_fork_flag(self):
        with self.assertRaisesRegex(ValueError, "full reviewed"):
            ask.ask(self.out, "prime", at_commit=self.m["head"])
        with self.assertRaisesRegex(ValueError, "Only priming"):
            ask.ask(self.out, "fork", "one", "where", at_commit=self.m["head"])
        with self.assertRaisesRegex(ValueError, "exact overview"):
            ask.ask(self.out, "prime", snapshot=True)
        self.preflight.assert_not_called()

    def test_change_check_uses_immutable_scoped_trees(self):
        before = {"stay": "a", "old": "b", "change": "c"}
        after = {"stay": "a", "new": "b", "change": "d"}
        m = dict(format=2, head="a"*40, id="x", profile="lab", root=str(self.root), tree=pack.identity(before))
        with patch.object(overview, "tree", side_effect=[before, after]):
            result = overview.changes(m)
        self.assertEqual(result["snapshot_commit"], "a"*40)
        self.assertEqual(result["added"], ["new"])
        self.assertEqual(result["modified"], ["change"])
        self.assertEqual(result["removed"], ["old"])
        self.assertFalse(result["current"] or result["sent"])
        with patch.object(overview, "tree", return_value=after), self.assertRaisesRegex(ValueError, "recorded commit"):
            overview.changes(m)
        self.preflight.assert_not_called()

    def test_graph_checks_both_hashes_scope_tracking_and_source_edges(self):
        dbpath = self.out / "local.db"
        rows = {}
        for path, source in {"api.py": 'import extension\nx = "native.c"\n',
                             "impl.rs": "#[pymodule]\nfn extension() {}\n",
                             "native.c": "int main() {}", "other.py": "class Test: pass",
                             "draft.py": "pass", "old.py": "pass"}.items():
            r = rows[path] = overview.Entry(path, len(source), "code", digest=pack.sha(source.encode()))
            overview.describe(r, path, source)
        with contextlib.closing(sqlite3.connect(dbpath)) as db:
            db.executescript("CREATE TABLE files(path,sha,tracked); CREATE TABLE meta(key,value);"
                             "CREATE TABLE edges(src,dst,kind,basis);")
            db.execute("INSERT INTO meta VALUES('root',?)", (str(pack.REPO),))
            db.executemany("INSERT INTO files VALUES(?,?,?)",
                           [(n, r.digest if n != "old.py" else "stale", n != "draft.py") for n, r in rows.items()])
            db.executemany("INSERT INTO edges VALUES(?,?,?,?)", [
                ("api.py", "other.py", "imports", "indexed"), ("api.py", "other.py", "imports", "inferred"),
                ("old.py", "api.py", "calls", "indexed"), ("api.py", "old.py", "imports", "indexed"),
                ("draft.py", "api.py", "tests", "indexed"), ("other.py", "api.py", "calls", "ambiguous"),
                ("native.c", "api.py", "mentions", "inferred")])
            db.commit()
        edges, stats = graph_rank.read_graph(rows, "ags", dbpath)
        self.assertEqual(set(edges), {("api.py", "other.py", "imports", "indexed"),
                                      ("api.py", "impl.rs", "extension", "source"),
                                      ("api.py", "native.c", "references", "source")})
        self.assertEqual(stats["matched"], 4)
        self.assertGreater(rows["api.py"].signals.score(), rows["old.py"].signals.score())
        with self.assertRaisesRegex(ValueError, "No matching"):
            graph_rank.read_graph(rows, "lab", dbpath)

    def test_budget_preserves_small_areas_connected_code_and_aliases(self):
        rows = {n: overview.Entry(n, 12, "code", lines=["name", "two" * 200], intro={1}) for n in
                ("popular/main.py", "popular/bridge.py", "niche/a.py", "niche/copy.py")}
        rows["niche/copy.py"].oid = "niche/a.py"
        rows["popular/main.py"].signals.peers.update(["a", "b", "c"])
        rows["popular/bridge.py"].signals.peers.add("x")
        self.assertEqual(evidence.choose(rows, rows, 100, len, set(), "connections"), 2)
        self.assertEqual([r.quoted for r in rows.values()], [{1}, {1}, {1}, set()])
        self.assertIn("identical", rows["niche/copy.py"].reason)

    def test_committed_source_lookup_filters_private_lines_and_rejects_other_paths(self):
        listing = {"core.py": ("100644", "a"*40, 22), "secret.py": ("100644", "b"*40, 3)}
        m = dict(format=2, profile="lab", root=str(self.root), head="c"*40, tree=pack.identity(listing))
        r = overview.Entry("a"*40, 22, "code", form="locator", lines=["old()", "/home/u/data"], withheld={2})
        with patch.object(pack, "check", return_value=m), patch.object(overview, "tree", return_value=listing) as tree, \
                patch.object(overview, "collect", return_value={"core.py": r}) as read:
            hit = retrieval.source_range(self.out, "core.py", "1:2")
            tree.assert_called_once_with(self.root, m["head"], "lab")
            self.assertEqual(hit["lines"], ["1|old()", "2|[withheld]"])
            self.assertFalse(hit["sent"])
            for name in ("../core.py", "secret.py", "draft.py"):
                with self.assertRaises(ValueError):
                    retrieval.source_range(self.out, name, "1:2")
            read.assert_called_once()

    def test_markdown_outline_includes_sections_and_late_qualifications(self):
        r = overview.Entry("abc", 120, "doc")
        overview.describe(r, "paper.md", "# Report\n## Method\n## Scaling\n### Details\n### Negative result\n")
        self.assertIn("Scaling@3", r.hint)
        self.assertIn("Negative result@5", r.hint)

    def test_sizes_families_and_versioned_classes_are_searchable(self):
        words = set(retrieval.terms("Qwen35 27B V9Engine Q57Graph"))
        self.assertEqual(words, {"qwen35", "qwen", "27b", "v9", "engine", "q57", "graph"})

    def test_definition_join_requires_fresh_endpoints_and_unique_indexed_call(self):
        dbpath = self.root / "symbols.db"
        names = ("aa/driver.py", "bb/lib.py", "cc/other.py", "dd/stale.py")
        rows = {n: overview.Entry(n, 22, "code", lines=["def work():", "    pass"], digest=n) for n in names}
        with contextlib.closing(sqlite3.connect(dbpath)) as db:
            db.executescript("""
                CREATE TABLE projects(name,root_path);
                CREATE TABLE file_hashes(project,rel_path,sha256);
                CREATE TABLE nodes(id,project,file_path,start_line,end_line,name,label);
                CREATE TABLE edges(project,source_id,target_id,type,properties);
            """)
            db.execute("INSERT INTO projects VALUES ('p',?)", (str(pack.REPO),))
            for i, n in enumerate(names):
                db.execute("INSERT INTO file_hashes VALUES ('p',?,?)", (n, "old" if i == 3 else n))
                db.execute("INSERT INTO nodes VALUES (?,'p',?,1,2,'work','Function')", (i, n))
            for a, b, count, strategy in [(0,1,1,"import"), (0,1,1,"import"), (0,2,2,"import"),
                                         (0,2,1,"unique_name"), (1,2,1,"import"), (3,2,1,"import")]:
                db.execute("INSERT INTO edges VALUES ('p',?,?,'CALLS',?)",
                           (a, b, json.dumps(dict(candidates=count, strategy=strategy))))
            db.commit()
        edges = [(names[a], names[b], "calls", "indexed") for a,b in [(0,1), (0,2), (3,2)]]
        self.assertEqual(evidence.read_units(rows, "ags", edges, dbpath), 3)
        self.assertEqual(rows[names[1]].units[1, 2].external, {names[0]})
        self.assertFalse(rows[names[2]].units[1, 2].callers)
        self.assertFalse(rows[names[3]].units)

    def test_counted_ranges_do_not_parse_embedded_markup(self):
        lines = ["abc", "", "## a/", "[9] x", "# Graph", ":1+9"]
        text = "\n# Directory index\n## src/\n[1] real.py | x@1\n"
        text += evidence.block(lines, {1, 3, 4, 5, 6}) + "[2] b.py\n# Graph\n## calls/indexed\n1>2\n"
        docs, links, numbers = retrieval.ranges(text)
        self.assertEqual(set(docs), {"src/real.py", "src/b.py"})
        self.assertEqual(numbers["src/real.py"][-1], (6, ":1+9"))
        self.assertEqual(links, {("src/real.py", "src/b.py", "calls/indexed")})
        with self.assertRaises(ValueError):
            retrieval.ranges(text.replace(":3+4", ":3+400"))

    def test_no_fixed_source_symbol_cap_and_no_private_locations(self):
        r = overview.Entry("abc", 4000, "code")
        text = "".join(f"def method_{i}(): pass\n" for i in range(90))
        overview.describe(r, "functions.py", text + "@module.decorator\n# a@example.test\n# /home/x\n")
        self.assertIn("method_89@90", r.hint)
        self.assertEqual(r.withheld, {92, 93})

    def test_focus_requires_safe_text_and_omits_only_flagged_lines(self):
        r = overview.Entry("abc", 100, "code")
        overview.describe(r, "impl.py", "def core():\n    x = '/home/foo'\n    return x\n")
        r.units[1, 3] = evidence.Unit(1, 3, "core", {"other"}, {"other"})
        rows = {"impl.py": r}
        evidence.choose(rows, rows, 200, len, set(rows), "connections")
        self.assertEqual(r.quoted, {1, 3})
        self.assertNotIn("/home/", r.snippet)
        self.assertEqual(evidence.metrics(rows)["bridge_covered"], 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            evidence.choose(rows, rows, 200, len, {"missing.py"}, "connections")
        with self.assertRaisesRegex(ValueError, "exceed"):
            evidence.choose(rows, rows, 5, len, set(rows), "connections")

    def test_cross_area_priority_and_complete_body_check(self):
        row = overview.Entry("abc", 900, "code", lines=["x"]*100)
        row.units = {(1, 2): evidence.Unit(1, 2, "lead", {"a","b","c"}),
                     (3, 4): evidence.Unit(3, 4, "local", {"a","b"}),
                     (5, 7): evidence.Unit(5, 7, "other", {"d"}, {"d"})}
        order = evidence.decisions({"core.py": row}, "connections")
        self.assertEqual([x[-1] for x in order], [(1, 2), (5, 7), (3, 4)])
        self.assertFalse(evidence.complete(row.units[5, 7], {5, 7}, row.lines))

    def test_payload_search_and_relationships_do_not_use_external_metadata(self):
        sample = ("\n### area/client.py\n9|def call(): pass\n# Directory index\n"
                  "## area/\n[1] client.py | call@9\n[2] engine.py | run@10\n"
                  "\n# Graph\n1 | imports/indexed | 2\n")
        docs, edges = retrieval.parse(sample)
        self.assertEqual(docs["area/client.py"][1], "def call(): pass")
        self.assertEqual(edges, {("area/client.py", "area/engine.py", "imports/indexed")})

    def test_one_base_two_forks_resume(self):
        base = self.send("prime")["session"]
        first = self.send("fork", "research", "Evidence?")
        design = self.send("fork", "design", "Alternatives?", "refactor")
        resumed = self.send("resume", "design", "Verify?")
        self.assertEqual(resumed["session"], design["session"])
        self.assertEqual(resumed["mode"], "refactor")
        self.assertEqual(len({base, first["session"], design["session"]}), 3)
        self.assertEqual(ask.sessions(self.out)["forks"]["research"]["turns"], 1)
        self.assertEqual(["-f" in c for c in self.calls], [True, False, False, False])
        self.assertEqual(["--fork" in c for c in self.calls], [False, True, True, False])
        self.assertEqual([c[c.index("--session")+1] for c in self.calls[1:]], [base, base, design["session"]])
        with self.assertRaises(ValueError):
            self.send("prime")
        with self.assertRaises(ValueError):
            ask.ask(self.out, "resume", "design", "Stale?", snapshot=True)

    def test_wrong_fork_or_swapped_id(self):
        self.send("prime")
        self.send("fork", "research", "Question?")
        path = self.out / "forks/research/session.json"
        original = json.loads(path.read_text())
        for change in ({"fork": "design"}, {"session": "ses_other"}):
            self.writer.write_auto(path, json.dumps(original | change))
            with self.assertRaises(ValueError):
                self.send("resume", "research", "More?")
        self.assertEqual(len(self.calls), 2)

    def test_local_usage_weights_only_first_fork_turns(self):
        self.tokens = dict(input=500, cache=dict(read=0, write=0))
        self.send("prime")
        self.tokens = dict(input=5, cache=dict(read=90, write=5))
        self.send("fork", "a", "First?")
        self.tokens = dict(input=30, cache=dict(read=270, write=0))
        self.send("resume", "a", "More?")
        self.tokens = dict(input=5, cache=dict(read=5, write=0))
        self.send("fork", "b", "Second?")
        self.preflight.reset_mock()
        report = ask.usage_report(self.out)
        self.preflight.assert_not_called()
        self.assertEqual(report["forks_cached_pct"], 86.36)
        self.assertEqual({(t["action"], t["fork"]): t["cached_pct"] for t in report["turns"]},
                         {("prime", ""): 0, ("fork", "a"): 90, ("resume", "a"): 90, ("fork", "b"): 50})

    def test_missing_usage_and_inconsistent_old_turn(self):
        self.send("prime")
        self.send("fork", "a", "First?")
        self.send("resume", "a", "More?")
        report = ask.usage_report(self.out)
        self.assertIsNone(report["forks_cached_pct"])
        self.assertTrue(all(r["cached_pct"] is None for r in report["turns"]))
        self.assertIsNone(ask.cached_percent([dict(input=0, cache_read=0, cache_write=0)]))
        log = self.out / "forks/a/turn-0001/events.jsonl"
        event = json.loads(log.read_text())
        event["part"]["tokens"] = {"input": 3}
        self.writer.write_auto(log, json.dumps(event))
        with self.assertRaisesRegex(ValueError, "Usage mismatch"):
            ask.usage_report(self.out)

    def test_reopen_by_base_and_discover_only_this_project(self):
        base = self.send("prime")["session"]
        data = self.out.parent / "data"
        self.enterContext(patch.dict(os.environ, XDG_DATA_HOME=str(data)))
        self.enterContext(patch.object(ask, "payloads", return_value={self.work}))
        self.assertEqual(ask.packs(self.root), [])
        dbpath = ask.db_path(os.environ)
        self.writer.mkdir_auto(dbpath.parent, exist_ok=False)
        with contextlib.closing(sqlite3.connect(dbpath)) as db:
            db.execute("CREATE TABLE session_v2(id, directory, title, fork_session_id, "
                       "parent_id, idle_outcome, time_created)")
            db.execute("INSERT INTO session_v2 VALUES(?,?,?,NULL,NULL,'succeeded',1)",
                       (base, str(self.out), "Birdseye " + self.m["id"][:16]))
            db.commit()
        self.assertEqual(ask.packs(self.root.parent), [])
        self.assertEqual([r["base"] for r in ask.packs(self.root)], [base])
        with patch.object(ask, "scratch", side_effect=Path):
            self.assertEqual(ask.locate(base), self.out)


if __name__ == "__main__":
    unittest.main()
