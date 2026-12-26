"""Map a changing research directory without loading any of its code."""
from pathlib import Path
import hashlib
import io
import json
import sqlite3
import unittest
from unittest.mock import patch

from _refactor import experiment_map as nav


class ExperimentMapTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(nav.graph.SCHEMA)
        self.folder = nav.graph.LAB / "CAT_CAS/active/example"
        self.data = {}
        self.add("BAND222.md", "# A measurement\nCORE_TARGET: Q34 signals\nREPRO: check.py\n")
        self.add("REPLAY222.md", "# Reproduce\n")
        self.add("TRANSFER224.md", "# A plan\n", tracked=False)
        for name in ("check222.py", "t222_results.json", "t222_promises224.json",
                     "t1222_notes.json", "Proof.lean", "other/child222.py"):
            self.add(name)
        for src, dst, kind, basis in [
            ("BAND222.md", "t222_results.json", "links", "explicit"),
            ("BAND222.md", "check222.py", "reproduces", "inferred"),
            ("REPLAY222.md", "Proof.lean", "links", "explicit"),
            ("TRANSFER224.md", "BAND222.md", "links", "explicit"),
            ("BAND222.md", "t1222_notes.json", "calls", "ambiguous"),
        ]:
            self.db.execute("INSERT INTO edges VALUES(?,?,?,?,3,'')",
                            (str(self.folder / src), str(self.folder / dst), kind, basis))
        for mock in (patch.object(nav.graph, "regular", return_value=True),
                     patch.object(Path, "read_bytes", lambda p: self.data[p.relative_to(nav.graph.ROOT)]),
                     patch.object(Path, "open", lambda p, *a, **k: io.BytesIO(
                         self.data[p.relative_to(nav.graph.ROOT)]))):
            mock.start()
            self.addCleanup(mock.stop)

    def add(self, name, text="", tracked=True):
        return self.add_relative(self.folder.relative_to(nav.graph.LAB) / name, text, tracked)

    def add_relative(self, relative, text="", tracked=True):
        path = nav.graph.LAB / relative
        self.data[path] = text.encode()
        self.db.execute("INSERT INTO files(path,sha,bytes,tracked) VALUES(?,?,?,?)",
                        (str(path), hashlib.sha256(text.encode()).hexdigest(), len(text), tracked))
        return path

    def report(self, **kwargs):
        return nav.build(self.db, "example", lambda _, name: Path(name) in self.data, **kwargs)

    def families(self, root, **kwargs):
        return nav.build(self.db, str(root), lambda _, name: Path(name) in self.data, **kwargs)

    def test_named_reports_keep_drafts_and_nested_sources_separate(self):
        root = nav.REPORTS.relative_to(nav.graph.LAB)
        for name in ("fir.md", "fir.py", "fir_tree.md", "fir_tree_bank.json",
                     "verify_fir_tree.py", "FirTree.lean", "FIR_TEST.md", "first.py",
                     "pdf/fir.pdf", "other.py"):
            self.add_relative(root / name, "# Title")
        self.add_relative(root / "other.md", tracked=False)
        view = self.families(nav.REPORTS, detail=True)
        result = {row["path"]: row["group"] for row in view["inventory"]}
        self.assertEqual(len(result), len(view["inventory"]))
        self.assertEqual(set(view["families"]), {"fir", "fir_tree"})
        self.assertEqual(result["FIR_TEST.md"], "fir")
        self.assertEqual(result["first.py"], "shared")
        self.assertEqual(result["other.py"], "shared")
        self.assertEqual(result["pdf/fir.pdf"], "pdf/")
        entry, = self.families(nav.REPORTS, band="fir_tree")["entries"]
        self.assertEqual(set(entry["companions"]), {"verify_fir_tree.py", "FirTree.lean", "fir_tree_bank.json"})
        self.assertFalse(entry["links"])
        self.assertIn("fir_tree.md", entry["guides"])
        with self.assertRaises(ValueError):
            self.families(nav.REPORTS, band="other")

    def test_series_match_only_scoped_version_and_wave_tokens(self):
        for folder, names in (
            (nav.NEO, ["run_wave61_63_master.py", "wave61_63_results.json", "wave77_v47.py",
                       "wave77a_result.json", "newwave77.py", "wave61_wave77.json"]),
            (nav.CATOS, ["catos_v446_main.py", "catos_v446_results.json", "catos_v446.lean",
                         "misc_v47.py", "catos_v446_v447.py", "catos_v446extra.py"]),
        ):
            for name in names:
                self.add_relative(folder.relative_to(nav.graph.LAB) / name)
            view = self.families(folder, detail=True)
            self.assertEqual(view["files"], 6)
            self.assertEqual([row["path"] for row in view["inventory"] if row["group"] == "shared"],
                             sorted(names[-2:]))
        self.assertEqual(self.families(nav.NEO)["families"], ["wave77", "wave61_63"])
        self.assertEqual(self.families(nav.CATOS)["families"], ["v446", "v47"])
        self.assertIn("catos_replay 446", self.families(nav.CATOS, band="v446")["notice"])
        self.assertEqual(self.families(nav.CATOS, band="v446")["files"], 3)
        self.assertNotIn("notice", self.families(nav.CATOS, band="v47"))
        self.add("wave77.py")
        with self.assertRaises(ValueError):
            self.report(band="wave77")

    def test_withdrawal_requires_a_current_tracked_record(self):
        root = nav.COMPASS / "automorphic_instruments/one_digit"
        path = root.relative_to(nav.graph.LAB)
        note = self.add_relative(path / "FREEZE292.md", "**Study 293 withdrawn before grading.**")
        self.add_relative(path / "PLAN293.md", "REPRO: verify293.py")
        self.add_relative(path / "measure293.py", tracked=False)
        view = self.families(root)
        self.assertIn("withdrawn", view["notice"])
        self.assertNotIn("293", view["bands"])
        self.assertNotIn("notice", nav.build(self.db, str(root), lambda *_: False))
        self.db.execute("UPDATE files SET tracked=0 WHERE path=?", (str(note),))
        self.assertNotIn("notice", self.families(root))

    def test_inventory_partitions_even_drafts_and_ambiguous_names(self):
        report = self.report(detail=True)
        members = report["inventory"]
        self.assertEqual(len(members), len(self.data))
        groups = {m["path"]: m["group"] for m in members}
        self.assertEqual(len(groups), len(self.data))
        self.assertEqual(groups["t1222_notes.json"], "shared")
        self.assertEqual(groups["t222_promises224.json"], "shared")
        self.assertEqual(groups["other/child222.py"], "other/")
        first, = self.report(limit=1)["entries"]
        self.assertEqual((first["group"], first["drafts"]), ("224", 1))
        self.assertNotIn("inventory", self.report())

    def test_brief_keeps_off_frame_label_and_excludes_drafts_and_child_claims(self):
        self.add("README.md", "CORE_TARGET: choose a digit\nOFF-FRAME: locate zeros")
        self.add("RESULTS.md", "Result: unreviewed", tracked=False)
        self.add("other/README.md", "Result: another experiment")
        brief = list(nav.brief(self.db, "example", lambda *_: True))
        self.assertIn("Question | choose a digit · README.md:1", brief)
        self.assertIn("Off-Frame | locate zeros · README.md:2", brief)
        self.assertFalse(any(line.startswith("Result") for line in brief))

    def test_numbered_reports_need_two_tracked_replays_in_the_same_series(self):
        self.folder /= "one_digit"
        self.add("BAND222.md")
        for n in ("73", "227", "228", "229", "230"):
            self.add(f"check{n}.py", tracked=n != "230")
            self.add(f"REPORT{n}.md", f"REPRO: python3 check{n}.py")
            script = "227" if n == "228" else n
            self.add(f"RUN{n}.md", f"REPRO: check{script}.py", tracked=n != "229")
            self.add(f"PLAN{n}.md", f"REPRO: check{n}.py")
        files = nav.indexed(self.db, self.folder)
        found = nav.numbered_guides(self.folder, files)
        self.assertEqual(list(found), ["227"])
        self.assertEqual(len(nav.partition(self.folder, files, found)["227"]), 4)

    def test_study_requires_matching_title_and_tracked_local_check(self):
        self.folder /= "one_digit"
        self.add("BAND222.md")
        for n in range(269, 275):
            title = 999 if n == 270 else n
            script = "joint269.py" if n == 271 else f"joint{n}.py"
            self.add(f"STUDY{n}.md", f"# Study {title}. Test\n"
                     f"REPRO: bash ../compass_cpu.sh {script} --check\n", tracked=n != 272)
            if n != 274:
                self.add(f"joint{n}.py", tracked=n != 273)
        self.add("data269.json")
        self.add("between222and269.py")
        db = self.db
        out = nav.build(db, "one_digit", lambda *_: True, detail=True)
        self.assertEqual(set(out["bands"]), {"222", "269"})
        names = {x["path"]: x["group"] for x in out["inventory"]}
        self.assertEqual(names["data269.json"], "269")
        self.assertEqual(names["between222and269.py"], "shared")
        item, = nav.build(db, "one_digit", lambda *_: True, band="269")["entries"]
        self.assertIn("STUDY269.md", item["guides"])

    def test_report_replay_proof_and_later_work(self):
        report = self.report(band="222")
        entry, = report["entries"]
        self.assertEqual(entry["files"], 4)
        self.assertEqual(len(entry["links"]), 4)
        lines = "\n".join(nav.display(report))
        for label in ("Q34 signals", "check.py", "t222_results.json", "Proof.lean",
                      "TRANSFER224.md", "check222.py"):
            self.assertIn(label, lines)
        self.assertNotIn("t1222_notes", lines)
        self.data.pop(self.folder / "Proof.lean")
        self.assertNotIn("Proof.lean", "\n".join(nav.display(self.report(band="222"))))
        self.data[self.folder / "BAND222.md"] = b"changed"
        with self.assertRaisesRegex(ValueError, "Changed since indexing"):
            self.report(band="222")

    def test_scope_and_ambiguity(self):
        for bad in ("/outside", "../outside", "unknown"):
            with self.assertRaises(ValueError):
                nav.resolve(self.db, bad)
        with self.assertRaises(ValueError):
            self.report(band="22")
        self.add("nested/example/record.json")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            nav.resolve(self.db, "example")
        self.assertEqual(nav.resolve(self.db, "CAT_CAS/active/example"), self.folder)

    def test_short_unique_directory_suffixes_resolve_for_map_and_brief(self):
        first = self.add_relative("CAT_CAS/scans/c_wall_1_stconn/moonshot_core/README.md",
                                  "CORE_TARGET: wall one\n")
        second = self.add_relative("CAT_CAS/scans/c_wall_2_multitape/moonshot_core/README.md",
                                   "CORE_TARGET: wall two\n")
        self.assertEqual(nav.resolve(self.db, "c_wall_1_stconn/moonshot_core"), first.parent)
        self.assertEqual(nav.resolve(self.db, "c_wall_2_multitape/moonshot_core"), second.parent)
        report = nav.build(self.db, "c_wall_1_stconn/moonshot_core", lambda *_: True)
        self.assertEqual(report["scope"], str(first.parent.relative_to(nav.graph.LAB)))
        brief = list(nav.brief(self.db, "c_wall_2_multitape/moonshot_core", lambda *_: True))
        self.assertIn("Question | wall two", "\n".join(brief))

    def test_ambiguous_short_suffix_lists_bounded_full_choices(self):
        matches = [self.add_relative(f"CAT_CAS/{name}/c_wall/shared/moonshot_core/README.md").parent
                   for name in ("a", "b", "c", "d")]
        with self.assertRaisesRegex(ValueError, "Ambiguous") as raised:
            nav.resolve(self.db, "c_wall/shared/moonshot_core")
        message = str(raised.exception)
        choices = [str(path.relative_to(nav.graph.LAB)) for path in sorted(matches)]
        for choice in choices[:3]:
            self.assertIn(choice, message)
        self.assertNotIn(choices[3], message)

    def test_literal_special_characters_and_component_boundaries(self):
        literal = self.add_relative("CAT_CAS/special_dir_%[x]/moonshot_core/README.md")
        self.add_relative("CAT_CAS/specialXdir_%[x]/moonshot_core/README.md")
        self.assertEqual(nav.resolve(self.db, "special_dir_%[x]/moonshot_core"), literal.parent)
        for bad in ("shot_core", "dir_%[x]/moonshot_core", "special_dir_%[x]/moonshot_corex"):
            with self.assertRaisesRegex(ValueError, "No indexed Lab path"):
                nav.resolve(self.db, bad)

    def test_exact_indexed_path_and_root_precedence(self):
        exact = self.add_relative("exact/leaf/README.md").parent
        self.add_relative("CAT_CAS/nested/exact/leaf/README.md")
        self.assertEqual(nav.resolve(self.db, "exact/leaf"), exact)
        self.assertEqual(nav.resolve(self.db, "."), nav.graph.LAB)
        self.assertEqual(nav.resolve(self.db, str(nav.graph.LAB)), nav.graph.LAB)
        rooted = self.add_relative("CAT_CAS/root_only/moonshot_core/README.md").parent
        with self.assertRaisesRegex(ValueError, "No indexed Lab path"):
            nav.resolve(self.db, str(nav.graph.LAB / "root_only/moonshot_core"))
        self.assertEqual(nav.resolve(self.db, str(rooted.relative_to(nav.graph.LAB))), rooted)

    def test_ordinary_folders_keep_their_guides_first(self):
        self.add("other/README.md", "# A study")
        self.add("other/_archive/old.py")
        self.add("other/_archive/previous.py")
        report = nav.build(self.db, "other", lambda *_: True, limit=1)
        self.assertEqual(report["entries"][0]["group"], ".")
        self.assertIn("A study", "\n".join(nav.display(report)))

    def test_initial_band_needs_a_matching_reproduction_command(self):
        self.add("README.md", "REPRO: python3 -B ./score190.py --check\n")
        self.add("PROTOCOL.md", "REPRO: python3 -B score1190.py\n")
        self.add("t190_catalogue.json")
        self.add("score190.py")
        for script in ("score190.py", "check222.py"):
            self.db.execute("INSERT INTO edges VALUES(?,?,'reproduces','inferred',1,'')",
                            (str(self.folder / "README.md"), str(self.folder / script)))
        report = self.report(band="190")
        entry, = report["entries"]
        self.assertEqual(entry["files"], 2)
        self.assertEqual(list(entry["guides"]), ["README.md"])
        self.assertEqual([Path(r["target"]).name for r in entry["links"]], ["score190.py"])

    def test_logical_maps_preserve_pinned_paths_and_keep_drafts_unassigned(self):
        self.folder = nav.LEGACY
        for name in ("HANDOFF.md", "handoff_study.py", "test_handoff.py", "handoff.json",
                     "GRAPH.md", "ags_graph.py", "replay_manifests/old.json"):
            self.add(name)
        self.add("unreviewed.py", tracked=False)
        for folder in (nav.RESEARCH, nav.TOOLS):
            self.folder = folder
            self.add("README.md")
            self.add("new/README.md")

        def view(name):
            return nav.build(self.db, name, lambda *_: True, detail=True)

        studies = view("_research")
        tools = view("_tools")
        self.assertEqual(studies["base"], ".")
        handoff = next(e for e in studies["entries"] if e["group"] == "HANDOFF")
        self.assertEqual(handoff["drivers"], ["_refactor/handoff_study.py"])
        self.assertEqual(handoff["files"], 4)
        self.assertIn("_refactor/HANDOFF.md", "\n".join(nav.display(studies)))
        paths = [m["path"] for v in (studies, tools) for m in v["inventory"]]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn("_refactor/replay_manifests/old.json", paths)
        self.assertIn("_research/new/README.md", paths)
        self.assertNotIn("_refactor/unreviewed.py", paths)
        physical = view("_refactor")
        other = [m["path"] for m in physical["inventory"] if m["group"] == "unassigned"]
        self.assertEqual(other, ["unreviewed.py"])
        self.assertEqual(view(".")["files"], len(self.data))
        self.assertEqual(view("_research/README.md")["files"], 1)
        self.assertEqual(view("_tools/README.md")["files"], 1)

    def test_folder_brief_shows_scoped_verified_project_card_caveats(self):
        self.add("README.md", "# Demo\nCORE_TARGET: scoped work\n")
        self.add("child/PROJECT_CARD.json", json.dumps({
            "status": "CHILD_STATUS", "path": "CAT_CAS/active/example/child"}))
        card = self.add("PROJECT_CARD.json", json.dumps({
            "path": "CAT_CAS/active/example",
            "status": "ACTIVE_FRONTIER",
            "front_door": "README.md",
            "honest_limitations": "Small sample only; no general claim.",
            "do_not_cite": ["sealed status", "raw distance"]}))
        lines = list(nav.brief(self.db, "example", lambda *_: True))
        text = "\n".join(lines)
        self.assertIn("Project status | ACTIVE_FRONTIER", text)
        self.assertIn("owning project", text)
        self.assertIn("CAT_CAS/active/example", text)
        self.assertIn("Front door | README.md · verified", text)
        self.assertIn("Project limit | Small sample only; no general claim.", text)
        self.assertIn("Do not cite | sealed status; raw distance", text)
        self.assertNotIn("CHILD_STATUS", text)

        # Invalid front-door paths invalidate the card; stale bytes are ignored.
        self.data[card] = json.dumps({
            "path": "CAT_CAS/active/example", "status": "ACTIVE_FRONTIER",
            "front_door": "../../outside/README.md"}).encode()
        self.db.execute("UPDATE files SET sha=? WHERE path=?",
                        (hashlib.sha256(self.data[card]).hexdigest(), str(card)))
        self.assertNotIn("Project status", "\n".join(
            nav.brief(self.db, "example", lambda *_: True)))
        self.add_relative("CAT_CAS/active/bad/PROJECT_CARD.json", "{not json")
        self.add_relative("CAT_CAS/active/bad/README.md", "CORE_TARGET: bad\n")
        self.assertNotIn("Project status", "\n".join(
            nav.brief(self.db, "bad", lambda *_: True)))
        self.add_relative("CAT_CAS/active/missing/PROJECT_CARD.json", json.dumps({
            "path": "CAT_CAS/active/missing", "status": "ACTIVE",
            "front_door": "../outside/README.md"}))
        self.add_relative("CAT_CAS/active/missing/README.md", "CORE_TARGET: missing\n")
        self.assertNotIn("Project status", "\n".join(
            nav.brief(self.db, "missing", lambda *_: True)))
        stale = self.add_relative("CAT_CAS/active/stale/PROJECT_CARD.json", json.dumps({
            "path": "CAT_CAS/active/stale", "status": "STALE_STATUS"}))
        self.add_relative("CAT_CAS/active/stale/README.md", "CORE_TARGET: stale\n")
        self.data[stale] = b'{"status":"CHANGED"}'
        self.assertNotIn("Project status", "\n".join(
            nav.brief(self.db, "stale", lambda *_: True)))

    def test_brief_labels_claims_and_separates_reuse_from_dependencies(self):
        self.add("README.md",
                 "# Demo\nStatus: ACTIVE_LOCAL\nResult: unreviewed __win__\n"
                 "Reuse: helper.py\nNext: compare again\n")
        self.db.execute("INSERT INTO edges VALUES(?,?,'loads','inferred',4,'')",
                        (str(self.folder / "BAND222.md"),
                         str(self.folder / "t222_results.json")))
        self.add("RESULTS.md",
                 "```\nResult: fenced fake\nStatus: FAKE_STATUS\n```\n"
                 "    Result: indented fake\n")
        lines = list(nav.brief(self.db, "example", lambda *_: True))
        text = "\n".join(lines)
        self.assertIn("Status | ACTIVE_LOCAL · README.md:2", text)
        self.assertIn("Claim | unreviewed __win__ · README.md:3", text)
        self.assertIn("Suggested reuse | helper.py · README.md:4", text)
        self.assertIn("Dependency | t222_results.json · 1 indexed caller", text)
        self.assertIn("Next | compare again · README.md:5", text)
        self.assertNotIn("Result |", text)
        self.assertNotIn("fenced fake", text)
        self.assertNotIn("indented fake", text)
        self.assertNotIn("FAKE_STATUS", text)

    def test_supersession_is_scoped_to_each_document_and_preserves_siblings(self):
        self.add("README.md",
                 "# Old\nResult: old win\nReuse: old.py\nNext: old check\n"
                 "REPRO: old_replay.py\n"
                 "Status: SUPERSEDED_BY_PHASE5_8R_FINAL_AND_REVERIFY\n")
        self.add("RESULTS.md",
                 "# Current\nStatus: ACTIVE_CURRENT\nResult: current finding\n"
                 "Reuse: current_helper.py\nNext: current check\n")
        lines = list(nav.brief(self.db, "example", lambda *_: True))
        text = "\n".join(lines)
        self.assertIn("Status | SUPERSEDED_BY_PHASE5_8R_FINAL_AND_REVERIFY · README.md:6", text)
        self.assertIn("Status | ACTIVE_CURRENT · RESULTS.md:2", text)
        self.assertIn("Claim | current finding · RESULTS.md:3", text)
        self.assertIn("Suggested reuse | current_helper.py · RESULTS.md:4", text)
        self.assertIn("Next | current check · RESULTS.md:5", text)
        for old in ("old win", "old.py", "old check", "old_replay.py"):
            self.assertNotIn(old, text)
        self.folder = nav.graph.LAB / "CAT_CAS/active/example2"
        self.add("README.md", "# Old\nSuperseded by: NEW_FINAL.md\nResult: old win\n")
        self.add("RESULTS.md", "Result: current win\n")
        lines = list(nav.brief(self.db, "example2", lambda *_: True))
        text = "\n".join(lines)
        self.assertIn("Superseded | NEW_FINAL.md · README.md:2", text)
        self.assertIn("Claim | current win · RESULTS.md:1", text)
        self.assertNotIn("old win", text)

    def test_specific_markdown_brief_is_isolated_and_flags_unavailable_evidence(self):
        self.add("README.md", "# Folder\nResult: sibling claim\n")
        doc = self.add("RESULTS.md", "# Exact\nQuestion: exact question\nResult: exact claim\n")
        lines = list(nav.brief(self.db, str(doc.relative_to(nav.graph.LAB)), lambda *_: True))
        text = "\n".join(lines)
        self.assertIn("Document | RESULTS.md", text)
        self.assertIn("Question | exact question · RESULTS.md:2", text)
        self.assertIn("Claim | exact claim · RESULTS.md:3", text)
        self.assertNotIn("sibling claim", text)
        self.assertNotIn("README.md", text)

        draft = self.add("DRAFT.md", "# Draft\nResult: draft claim\n", tracked=False)
        lines = list(nav.brief(self.db, str(draft.relative_to(nav.graph.LAB)), lambda *_: True))
        self.assertIn("Evidence | DRAFT.md · draft", "\n".join(lines))
        self.assertNotIn("draft claim", "\n".join(lines))
        stale = self.add("STALE.md", "# Stale\nResult: stale claim\n")
        self.data[stale] = b"changed bytes"
        lines = list(nav.brief(self.db, str(stale.relative_to(nav.graph.LAB)), lambda *_: True))
        self.assertIn("Evidence | STALE.md · stale", "\n".join(lines))
        self.assertNotIn("stale claim", "\n".join(lines))
        missing = self.add("MISSING.md", "# Missing\nResult: missing claim\n")
        self.data.pop(missing)
        lines = list(nav.brief(self.db, str(missing.relative_to(nav.graph.LAB)), lambda *_: True))
        self.assertIn("Evidence | MISSING.md · missing", "\n".join(lines))
        self.assertNotIn("missing claim", "\n".join(lines))
        self.assertNotIn("sibling claim", "\n".join(lines))
        titled = self.add("TITLE.md", "# Only Title\n")
        lines = list(nav.brief(self.db, str(titled.relative_to(nav.graph.LAB)), lambda *_: True))
        self.assertIn("Title | Only Title · TITLE.md:1", "\n".join(lines))
        self.assertFalse(any(line.startswith("Question |") for line in lines))

    def test_brief_dedupes_statuses_prioritizes_superseded_and_reads_dated_markers(self):
        self.add("README.md", "# Work\nStatus: DUP\nStatus: DUP\nResult: live claim\n")
        self.add("RESULTS.md",
                 "Status: ONE\nStatus: TWO\nStatus: THREE\n"
                 "Status: SUPERSEDED_BY_NEW\nResult: old leak\n")
        lines = list(nav.brief(self.db, "example", lambda *_: True))
        text = "\n".join(lines)
        self.assertEqual(text.count("Status | DUP · README.md:2"), 1)
        self.assertNotIn("README.md:3", text)
        statuses = [line for line in lines if line.startswith("Status |")]
        self.assertLessEqual(len(statuses), 3)
        self.assertIn("Status | SUPERSEDED_BY_NEW · RESULTS.md:4", statuses)
        self.assertIn("Claim | live claim · README.md:4", text)
        self.assertNotIn("old leak", text)
        self.folder = nav.graph.LAB / "CAT_CAS/active/dated"
        self.add("README.md", "# Old\n**SUPERSEDED (2026-12-02):** use newer protocol\n"
                              "Result: dated claim\nReuse: old.py\n")
        lines = list(nav.brief(self.db, "dated", lambda *_: True))
        text = "\n".join(lines)
        self.assertIn("Superseded | use newer protocol · README.md:2", text)
        self.assertNotIn("dated claim", text)
        self.assertNotIn("old.py", text)

    def test_state_bounds_reads_and_handles_null_size(self):
        grown = self.add("GROWN.md", "x")
        self.data[grown] = b"x" * (262144 + 1)
        self.assertEqual(nav._state(self.db, grown, lambda *_: True), (None, "unavailable"))
        null_size = self.add("NULLSIZE.md", "y")
        self.db.execute("UPDATE files SET bytes=NULL WHERE path=?", (str(null_size),))
        self.assertEqual(nav._state(self.db, null_size, lambda *_: True), (b"y", None))
