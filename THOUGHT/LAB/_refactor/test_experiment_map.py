"""Map a changing research directory without loading any of its code."""
from pathlib import Path
import hashlib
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
                     patch.object(Path, "read_bytes", lambda p: self.data[p.relative_to(nav.graph.ROOT)])):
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
