"""Exercise live indexing in memory, without a checkout copy or background tasks."""
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import live_graph as live, ags_graph as cli, graph_search as engines
else:
    import live_graph as live
    import ags_graph as cli
    import graph_search as engines


class SymbolPolicyTests(unittest.TestCase):
    def test_generated_artifact_families_and_retained_project_files(self):
        for path in (
            engines.HOLO / "models/tokenizer.json",
            engines.HOLO / "compression/models/new_package/vocab.json",
            engines.COMPASS / "unknown_geometry/holdout.json",
            engines.COMPASS / "subproject/deep/results.json",
            engines.COMPASS / "automorphic_instruments/spectral_90_100/references.json",
            engines.PMU / "screens/family10h_relation_more/generated_source/RELATION_GRAMMAR.json",
            engines.WALL_RUNS / "E154_audio_1024.json",
            engines.QEC_SWEEP / "v9/results/20260517T214104Z/sweep.json",
            engines.FORMULA / "v1/questions/lower_q27_1220/results/q27_entropy_filter_20260115_025731.json",
        ):
            self.assertTrue(engines.evidence_only(path), str(path))
        for path in (
            Path("LAW/SCHEMAS/proof.schema.json"),
            Path("other/tokenizer.json"),
            Path("other/results.json"),
            engines.COMPASS / "unrelated/holdout.json",
            engines.COMPASS / "unknown_geometry/relay.py",
            engines.COMPASS / "unknown_geometry/PROTOCOL.md",
            engines.COMPASS / "unknown_geometry/protocol.json",
            engines.COMPASS / "unknown_geometry/manifest.json",
            engines.COMPASS / "automorphic_instruments/spectral_90_100/seeds.json",
            engines.QEC_SWEEP / "v9/results/custom_run/config.json",
            engines.HOLO / "compression/models/new_package/config.json",
            engines.HOLO / "compression/models/new_package/tokenizer_config.json",
            engines.HOLO / "compression/models/new_package/docs/tokenizer.json",
            engines.PMU / "official/other/RELATION_GRAMMAR.json",
        ):
            self.assertFalse(engines.evidence_only(path), str(path))

    def test_calls_masks_only_regular_local_artifacts(self):
        included = engines.HOLO / "models/tokenizer.json"
        linked = engines.HOLO / "models/vocab.json"
        missing = engines.COMPASS / "trial/results.json"
        config = engines.HOLO / "models/config.json"
        with patch.object(Path, "resolve", lambda p: Path("/elsewhere") if p.name == "vocab.json" else p), \
             patch.object(Path, "is_file", lambda p: p.name != "results.json"):
            masks = engines.evidence_masks((str(config), str(linked), str(missing), str(included)))
        self.assertEqual(masks, [engines.ROOT / included])
        command = engines.call_command((), masks)
        read_only_mounts = [tuple(command[i+1:i+3]) for i, arg in enumerate(command) if arg == "--ro-bind"]
        self.assertIn(("/dev/null", str(engines.ROOT / included)), read_only_mounts)
        self.assertNotIn(("/dev/null", str(engines.ROOT / config)), read_only_mounts)
        self.assertIn((str(engines.call_policy_file()), "/cbm-config/codebase-memory-mcp/config.json"),
                      read_only_mounts)

    def test_only_calls_migrates_and_mask_changes_are_seen_by_cbm(self):
        previous = {"format": 2, "generation": "same"}
        self.assertFalse(engines.index_current("calls", previous, "same"))
        self.assertTrue(engines.index_current("semantic", previous, "same"))
        self.assertTrue(engines.index_current("docs", previous, "same"))
        with patch.object(Path, "write_text") as write:
            p = engines.ROOT / engines.HOLO / "models/tokenizer.json"
            engines.write_call_policy([p])
            engines.write_call_policy([p])
            engines.write_call_policy([])
        old, repeated, changed = [json.loads(call.args[0]) for call in write.call_args_list]
        self.assertEqual(old, repeated)
        self.assertNotEqual(old["ags_evidence_paths"], changed["ags_evidence_paths"])
        self.assertEqual(old["extra_extensions"], {})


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
        evidence = engines.COMPASS / "unknown_geometry/census.json"
        report = evidence.with_name("REPORT.md")
        digest = hashlib.sha256(self.data[self.target]).hexdigest()
        self.data[evidence] = json.dumps({"sources": {"producer": digest}, "counts": [1, 2]}).encode()
        self.data[report] = b"[The census](census.json)\n"
        self.assertTrue(engines.evidence_only(evidence))
        self.assertFalse(engines.evidence_only(report))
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
        with patch.object(live, "boundary"), patch.object(live, "db_token", return_value=""), \
             patch.object(live, "inventory", return_value=("abc", {}, self.old)) as inventory:
            self.assertFalse(live.refresh(self.db))
            inventory.return_value = ("def", {}, self.old)
            self.assertTrue(live.refresh(self.db))
            self.assertEqual(dict(self.db.execute("SELECT * FROM meta"))["head"], "def")

    def add_guides(self, files):
        """Use the real index and digest checks with in-memory file contents."""
        self.data.update({Path(p): text.encode() for p, text in files.items()})
        self.update({p: (1, 0, 0, 1, 1) for p in self.data})
        for mock in [
            patch.object(Path, "read_text", lambda p: p.read_bytes().decode()),
            patch.object(live.graph, "digest", lambda p: hashlib.sha256(self.data[p]).hexdigest()),
            patch.object(engines, "sem_run", side_effect=AssertionError("unexpected semantic lookup")),
            patch.object(engines, "docs_run", side_effect=AssertionError("unexpected document lookup")),
        ]:
            mock.start()
            self.addCleanup(mock.stop)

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

    def test_retry_waits_only_after_abort_and_is_bounded(self):
        old, meta = {"deferred": 100}, {"updated": "200"}
        self.assertFalse(engines.wait_for_quiet({}, meta, 220))
        self.assertTrue(engines.wait_for_quiet(old, meta, 220))
        self.assertFalse(engines.wait_for_quiet(old, meta, 320))
        self.assertFalse(engines.wait_for_quiet(old, {"updated": 1599}, 1600))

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
        with patch.object(engines.subprocess, "run", return_value=result), \
             patch.object(engines, "write_call_policy"), \
             patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_dir", return_value=False):
            self.assertIsNone(engines.call_index({}, ()))
            result.stderr = b"engine error"
            with self.assertRaises(RuntimeError):
                engines.call_index({}, ())
