"""Small full and incremental graph fixtures. Never execute research code."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from _refactor import ags_graph as cli, evidence_links as links, live_graph as live, research


def digest(data):
    return sha256(data).hexdigest()


def seal(coords):
    obj = dict(schema_family="CAT_CAS_HOLO_GEOMETRY", schema_version="1.4.0",
               geometry=dict(coordinates=coords))
    obj["object_digest"] = digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())
    return json.dumps(obj).encode()


class NestedInputs(unittest.TestCase):
    def test_frozen_coverage_includes_failed_lookups(self):
        index = links.input_catalog(live.ROOT)
        self.assertEqual([len(index[k]) for k in ("files", "targets", "history", "skeletons", "unresolved")],
                         [214, 624, 1, 2, 2])
        self.assertEqual(set(index["unresolved"].values()), {"region_cold.py", "verify_union.py"})
        for path, pin in index["skeletons"].values():
            self.assertEqual(digest((live.ROOT / links.LAB / path).read_bytes()), pin)
        for record in ("answers", "fresh"):
            src = links.COMPASS / "self_expanding_compass/replacement" / (record + ".holo")
            data = (live.ROOT / src).read_bytes()
            db = sqlite3.connect(":memory:")
            self.addCleanup(db.close)
            graph = live.graph.Graph(db, set())
            links.record(graph, src, data, index=index, sha=digest(data))
            self.assertEqual(set(db.execute(
                "SELECT dst,sha FROM holo_pins WHERE field LIKE 'skeleton/inputs/%'")),
                {(str(links.LAB / path), pin) for path, pin in index["skeletons"].values()})
            self.assertEqual(db.execute(
                "SELECT count(*) FROM holo_pins WHERE field='inputs/inquiry/auditor'").fetchone()[0], 1)


class SchoolInputs(unittest.TestCase):
    def test_all_projection_paths_and_seal_controls(self):
        from _tools.prediction_replay import projection
        index = links.prediction_catalog(live.ROOT)
        self.assertEqual(set(index["files"]), {p.name for p in links.PREDICTIONS})
        self.assertEqual(len(index["files"]), 32)
        pins = [pin for school in links.PREDICTIONS.values()
                for field, pin in links.prediction_fields(index["inputs"][school])]
        self.assertEqual((len(pins), len(set(pins))), (6752, 213))
        self.assertEqual(set(pins), set(index["targets"]))
        for path in index["targets"].values():
            self.assertTrue(links.member(path, 0))
        subset = index["inputs"]["58"]
        sealed = seal(dict(subset, archive=[42]))
        self.assertEqual(projection(sealed), subset)
        with self.assertRaisesRegex(ValueError, "digest"):
            projection(sealed.replace(b"[42]", b"[43]"))
        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            projection(seal(dict(subset, archive=[], extra="unreviewed")))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            projection(b'{"a":0,"a":0}')

    def test_original_sources_and_generator_invalidation(self):
        from _tools import compass_inventory

        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        graph = live.graph.Graph(db, set(links.SOURCE_RECORDS))
        files = set(links.SOURCE_RECORDS)
        for path, pin in links.SOURCE_RECORDS.items():
            blob = (live.ROOT / path).read_bytes()
            self.assertEqual(digest(blob), pin)
            links.record(graph, path, blob)
        self.assertFalse(list(db.execute("SELECT * FROM gaps")))
        self.assertEqual(db.execute("SELECT count(*) FROM holo_pins").fetchone()[0], 311)
        files.update(Path(p) for p, in db.execute("SELECT DISTINCT dst FROM holo_pins"))
        files.update(p for p, _ in links.GENERATORS)
        for path in files:
            db.execute("INSERT INTO files(path,sha,tracked,bytes) VALUES(?,?,1,1)",
                       (str(path), digest((live.ROOT / path).read_bytes())))
        links.link(graph, live.ROOT, live.graph.git)
        self.assertFalse(list(db.execute("SELECT * FROM gaps")))
        self.assertEqual(db.execute("SELECT count(*) FROM edges WHERE kind='holo_input'").fetchone()[0], 303)
        def generated():
            rows = compass_inventory.inventory(db)["inventory"]
            return [i for r in rows for i in r["inputs"] if i["state"] == "generated"]
        self.assertEqual(len(generated()), 8)
        self.assertEqual(len({i["sha256"] for i in generated()}), 3)
        record = links.SCHOOLS[68] / "school68.holo"
        with patch.object(links, "generated_sources", return_value={}):
            with self.assertRaisesRegex(ValueError, "Stale generated"):
                list(live.graph.trace(db, str(record), True, 1, ["holo_generated"], 10))
        # Simulate incremental relinking after the intermediate adapter changes.
        db.execute("UPDATE files SET sha='changed' WHERE path=?", (str(links.GENERATORS[2][0]),))
        db.execute("DELETE FROM edges WHERE basis='sha256'")
        links.link(graph, live.ROOT, live.graph.git)
        self.assertEqual({Path(i["path"]).name for i in generated()}, {"search66.py"})
        gaps = [d for d, in db.execute("SELECT detail FROM gaps WHERE reason='holo pin drift'")]
        self.assertEqual(sum(d.startswith("generated/") for d in gaps), 4)
        self.assertEqual(gaps.count(str(links.GENERATORS[2][0])), 3)

    def test_resealed_record_cannot_inherit_reviewed_roles(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        graph = live.graph.Graph(db, set())
        links.record(graph, next(iter(links.SOURCE_RECORDS)), seal(dict(sources=[digest(b"x")])))
        self.assertFalse(list(db.execute("SELECT * FROM holo_pins")))
        self.assertTrue(db.execute("SELECT 1 FROM gaps WHERE reason='invalid holo input'").fetchone())


class CompoundCitationTests(unittest.TestCase):
    def test_exact_pins_and_incremental_expiry(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        paths = set(links.CW08_PINS)
        graph = live.graph.Graph(db, paths)
        for path, sha in links.CW08_PINS.items():
            blob = (live.ROOT / path).read_bytes()
            self.assertEqual(digest(blob), sha)
            db.execute("INSERT INTO files(path,sha,tracked) VALUES(?,?,1)", (str(path), sha))
        graph.gap(links.CW08, 0, "declaration unresolved", links.CW08_ID)
        links.compound_citation(graph)
        self.assertEqual(set(db.execute("SELECT detail FROM edges WHERE kind='cites_theorem'")),
                         {(n,) for n in links.CW08_NAMES})
        self.assertFalse(list(db.execute("SELECT * FROM gaps")))
        for path, sha in links.CW08_PINS.items():
            for value in ("0" * 64, sha):
                db.execute("UPDATE files SET sha=? WHERE path=?", (value, str(path)))
                delta = live.DeltaGraph(db, paths)
                links.compound_citation(delta)
                delta.expire()
                self.assertEqual(db.execute("SELECT count(*) FROM edges").fetchone()[0],
                                 6 if value == sha else 0)
                self.assertEqual(db.execute("SELECT count(*) FROM gaps").fetchone()[0],
                                 0 if value == sha else 1)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.home = links.COMPASS / "test"
        self.src = self.home / "reader.holo"
        self.driver = self.home / "reader.py"
        self.data = {self.driver: b"raise RuntimeError('never execute')"}
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(live.graph, "regular", side_effect=lambda p: p in self.data))
        stack.enter_context(patch.object(live.graph, "digest", side_effect=lambda p: digest(self.data[p])))
        stack.enter_context(patch.object(Path, "read_bytes", lambda p: self.data[p.relative_to(live.ROOT)]))
        stack.enter_context(patch.object(Path, "stat", return_value=SimpleNamespace(st_size=128)))
        stack.enter_context(patch.object(Path, "is_file", return_value=True))
        self.old = None

    def index(self):
        stamps = {p: (len(data), int(digest(data)[:8], 16), 0, 0, 1) for p, data in self.data.items()}
        live.index(self.db, ("abc", {}, stamps), self.old)
        self.old = stamps

    def edges(self, kind):
        return {(Path(a), Path(b)) for a, b in self.db.execute(
            "SELECT src,dst FROM edges WHERE kind=?", (kind,))}

    def test_nested_input_expiry_duplicates_and_full_build_parity(self):
        pin = digest(self.data[self.driver])
        payload = seal({"inputs": {"a/b": [pin, pin], "label": "not a pin", "prior": "0" * 64}})
        index = json.dumps(dict(files={"test/reader.holo": digest(payload)},
                                targets={pin: str(self.driver.relative_to(links.LAB))},
                                history={}, skeletons={})).encode()
        self.data.update({self.src: payload, self.home / "other.py": self.data[self.driver]})
        self.enterContext(patch.object(links, "INPUT_PIN", digest(index)))
        self.index()
        self.assertFalse(self.edges("holo_input"))
        self.data[links.INPUT_INDEX] = index
        self.index()
        self.assertEqual(self.edges("holo_input"), {(self.src, self.driver)})
        self.assertEqual({row[0] for row in self.db.execute("SELECT field FROM holo_pins")},
                         {"inputs/a~1b/0", "inputs/a~1b/1"})
        self.assertEqual(list(self.db.execute(
            "SELECT detail FROM gaps WHERE reason='unresolved Compass input'")), [("inputs/prior",)])
        for path, changed in [(links.INPUT_INDEX, index + b" "), (self.driver, b"pass"),
                              (self.src, seal({"inputs": {"x": pin}}))]:
            saved = self.data[path]
            self.data[path] = changed
            if path == links.INPUT_INDEX:
                with self.assertRaisesRegex(ValueError, "Stale Compass"):
                    list(live.graph.trace(self.db, str(self.src), True, 1, ["holo_input"], 10))
            self.index()
            self.assertFalse(self.edges("holo_input"))
            self.data[path] = saved
            self.index()
            self.assertEqual(self.edges("holo_input"), {(self.src, self.driver)})
        fresh = sqlite3.connect(":memory:")
        self.addCleanup(fresh.close)
        live.index(fresh, ("abc", {}, self.old))
        for table in ("edges", "holo_pins", "gaps"):
            self.assertEqual(sorted(self.db.execute("SELECT * FROM " + table)),
                             sorted(fresh.execute("SELECT * FROM " + table)))

    def test_prediction_index_migration_tampering_and_fresh_build_parity(self):
        src = next(iter(links.PREDICTIONS))
        pin = digest(self.data[self.driver])
        body = {"inputs": {"nested": [pin, pin]}, "source": pin, "school": pin}
        payload = seal(dict(body, archive=[0] * 8))
        index = json.dumps(dict(files={src.name: digest(payload)},
                                inputs={links.PREDICTIONS[src]: body},
                                targets={pin: str(self.driver.relative_to(links.LAB))})).encode()
        self.data.update({src: payload, links.PREDICTION_INDEX: index})
        self.data[self.home / "copy.py"] = self.data[self.driver]
        self.enterContext(patch.object(links, "PREDICTION_PIN", digest(index)))
        self.enterContext(patch.object(links, "MAX_BYTES", 100))
        read = Path.read_bytes

        def small_only(path):
            if path == live.ROOT / src:
                raise AssertionError("Background scan materialized a large prediction")
            return read(path)

        self.enterContext(patch.object(Path, "read_bytes", small_only))
        with patch.object(links, "PREDICTIONS", {}), patch.object(live, "VERSION", "16"):
            self.index()
        self.assertFalse(self.edges("holo_input"))
        self.database_upgrade()
        original = list(self.db.execute("SELECT * FROM holo_pins ORDER BY field"))
        self.assertEqual(len(original), 4)
        # The older projection also calls its fields inputs/*. Its own seal is sufficient.
        self.assertTrue(list(live.graph.trace(self.db, str(src), True, 1, ["holo_input"], 10)))
        self.assertEqual(self.edges("holo_input"), {(src, self.driver)})
        # A new projection, a changed target and a resealed archive all invalidate links.
        for path, value in [(links.PREDICTION_INDEX, index + b" "), (self.driver, b"pass"),
                            (src, seal(dict(body, archive=[1] * 8)))]:
            saved = self.data[path]
            self.data[path] = value
            if path == links.PREDICTION_INDEX:
                with self.assertRaisesRegex(ValueError, "Stale Compass"):
                    list(live.graph.trace(self.db, str(src), True, 1, ["holo_input"], 10))
            self.index()
            self.assertFalse(self.edges("holo_input"))
            self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE src=?", (str(src),)).fetchone())
            self.data[path] = saved
            self.index()
            self.assertEqual(self.edges("holo_input"), {(src, self.driver)})
        self.assertEqual(original, list(self.db.execute("SELECT * FROM holo_pins ORDER BY field")))
        fresh = sqlite3.connect(":memory:")
        self.addCleanup(fresh.close)
        live.index(fresh, ("abc", {}, self.old))
        for table in ("edges", "holo_pins", "gaps"):
            self.assertEqual(sorted(self.db.execute("SELECT * FROM " + table)),
                             sorted(fresh.execute("SELECT * FROM " + table)))

    def test_screen_and_controller_resolve_only_matching_package_members(self):
        screen = links.PMU / "screens/family10h_relation_demo_v1"
        target = screen / "generated_source/nested/a.c"
        receipt = screen / "SOURCE_PACKAGE_RECEIPT.json"
        run = screen.name + "_0"
        controller = links.PMU / "runs" / run / "attempt_1/DISCOVERY_CONTROLLER_RESULT.json"
        self.data[target] = self.data[self.home / "a.c"] = self.data[self.home / "b.c"] = b"x" * 128
        item = dict(sha256=digest(self.data[target]), size_bytes=128)
        pkg = dict(run_id=run, schema="FAMILY10H_RELATION_DEMO_SOURCE_PACKAGE_V1",
                   files={"source/nested/a.c": item})
        self.data[receipt] = json.dumps(pkg).encode()
        self.data[controller] = json.dumps(dict(run_id=run, package=pkg)).encode()
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(receipt, target), (controller, target)})
        item["size_bytes"] = 1
        self.data[receipt] = json.dumps(pkg).encode()
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(controller, target)})
        self.data[target] = b"y" * 128
        self.index()
        self.assertFalse(self.edges("hash_ref"))
        self.assertFalse(list(links.packet_members(controller, dict(run_id="wrong", package=pkg))))
        pkg["files"] = {"source/../escape.c": item}
        self.assertFalse(list(links.packet_members(receipt, pkg)))

    def test_official_receipts_use_deployment_custody(self):
        run = "family10h_primary_minus_sham_local_paired_differential_v1_0"
        folder = links.PMU / "runs" / run / "attempt_1"
        package = "family10h_relation_spatial_demo"
        dst = links.PMU / "official" / package / "a.c"
        src = folder / "OFFICIAL_DEPLOYMENT_RECEIPT.json"
        self.data[dst] = self.data[self.home / "a.c"] = b"x" * 128
        custody = dict(schema="FAMILY10H_RELATION_SPATIAL_DEPLOYMENT_CUSTODY_V1",
                       local_paired_transaction_run_id=run, science_package_id=package,
                       transaction_run_id=package + "_0")
        pkg = dict(schema="FAMILY10H_LOCAL_PAIRED_SOURCE_PACKAGE_RECEIPT_V1", deployment_custody=custody,
                   files={"source/a.c": dict(sha256=digest(self.data[dst]), size_bytes=128)})
        obj = dict(schema="FAMILY10H_LOCAL_PAIRED_DEPLOYMENT_RECEIPT_V1", source_package=pkg)
        self.data[src] = json.dumps(obj).encode()
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(src, dst)})
        custody["transaction_run_id"] = "different_0"
        self.data[src] = json.dumps(obj).encode()
        self.index()
        self.assertFalse(self.edges("hash_ref"))

    def test_reconciliation_requires_git_bytes_at_the_recorded_location(self):
        folder = links.WALL / "nonhardware_qualification_12345678_subject_abcdef12"
        src = folder / "POST_SEAL_GIT_OBJECT_RECONCILIATION.json"
        dst = folder / "a.txt"
        self.data[dst] = self.data[self.home / "b.txt"] = b"x" * 128
        row = dict(difference_class="CRLF_WORKTREE_VS_LF_GIT_BLOB", relative_path="a.txt",
                   git_blob_byte_size=128, git_blob_sha256=digest(self.data[dst]))
        obj = dict(schema_id="CAT_CAS_PHASE6B6_POST_SEAL_GIT_OBJECT_RECONCILIATION_V1",
                   mismatch_count=1, mismatches=[row])
        self.data[src] = json.dumps(obj).encode()
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(src, dst)})
        row["git_blob_byte_size"] = 129
        self.data[src] = json.dumps(obj).encode()
        self.index()
        self.assertFalse(self.edges("hash_ref"))
        row["relative_path"] = "../a.txt"
        self.assertFalse(list(links.packet_members(src, obj)))

    def test_negative_streams_require_matching_root_and_case(self):
        base = links.WALL / "a/target/final_01234567_root/results/negative_tests"
        src = base / "case/result.json"
        row = dict(stderr_path="/root/catcas_phase6b6_portable_01234567/results/negative_tests/case/stderr.txt",
                   stderr_bytes=0)
        self.assertEqual(list(links.packet_members(src, row)),
                         [("/stderr_sha256", src.with_name("stderr.txt"), 0)])
        for part in ("01234567", "case/", "results/", "stderr.txt"):
            bad = dict(row, stderr_path=row["stderr_path"].replace(part, "wrong/"))
            self.assertFalse(list(links.packet_members(src, bad)))

    def test_reviewed_citations_track_unique_literals_and_registry_deltas(self):
        book = live.graph.XERJ_LINKS
        src = links.LAB / "area/notes.md"
        dst = links.LAB / "other/old/run.py"
        self.data[src] = b"See old/run.py"
        self.data[dst] = self.data[links.LAB / "decoy/old/run.py"] = b"pass"
        header = "\t".join(live.graph.XERJ_COLUMNS) + "\n"
        row = "a"*32 + "\tcitation\tarea/notes.md\tother/old/run.py\told/run.py\t-\t-\t-\tnote\n"
        self.data[book] = (header + row).encode()
        self.index()
        self.assertEqual(self.edges("citation"), {(src, dst)})
        self.data[src] = b"title\nSee old/run.py"
        self.index()
        self.assertEqual(self.db.execute("SELECT line FROM edges WHERE kind='citation'").fetchall(), [(2,)])
        for changed in (b"See xold/run.py", b"old/run.py\nold/run.py"):
            self.data[src] = changed
            self.index()
            self.assertFalse(self.edges("citation"))
        self.data[src] = b"See old/run.py"
        self.index()
        self.assertEqual(self.edges("citation"), {(src, dst)})
        self.data[book] = (header + row.replace("other/", "../other/")).encode()
        with self.assertRaisesRegex(ValueError, "Reviewed links changed"):
            list(live.graph.trace(self.db, str(src), True, 1, ["citation"], 1))
        self.index()
        self.assertFalse(self.edges("citation"))
        self.data[book] = (header + row).encode()
        self.index()
        self.assertEqual(self.edges("citation"), {(src, dst)})
        self.data.pop(book)
        self.index()
        self.assertFalse(self.edges("citation"))
        self.assertFalse(self.db.execute("SELECT 1 FROM gaps WHERE src=?", (str(book),)).fetchone())

    def test_reviewed_pair_is_one_edge_in_both_directions_across_refreshes(self):
        book = live.graph.XERJ_LINKS
        src = links.LAB / "area/notes.md"
        dst = links.LAB / "other/old/run.py"
        original = b"inventory old/run.py\n\npython old/run.py"
        self.data[src] = original
        self.data[dst] = b"pass"
        header = "\t".join(live.graph.XERJ_COLUMNS) + "\n"
        row = ("a"*32 + "\tcitation\tarea/notes.md\tother/old/run.py\told/run.py\t1,3\t"
               + digest(original) + "\t-\tinventory and command\n")
        self.data[book] = (header + row).encode()
        self.index()
        for a, b, outward in ((src, dst, True), (dst, src, False)):
            route, = live.graph.trace(self.db, str(a), outward, 1, ["citation"], 3)
            self.assertIn("L1, L3", route)
            self.assertIn(str(b), route)
        self.assertEqual(self.db.execute("SELECT count(*) FROM edges WHERE kind='citation'").fetchone(), (1,))
        for changed in (original.replace(b"inventory", b"example"), original + b"\nold/run.py"):
            self.data[src] = changed
            self.index()
            self.assertFalse(self.edges("citation"))
            self.assertFalse(self.db.execute("SELECT 1 FROM xerj_locations").fetchone())
            self.data[src] = original
            self.index()
            self.assertEqual(self.edges("citation"), {(src, dst)})
        self.data[book] = (header + row.replace("1,3", "1,2")).encode()
        self.index()
        self.assertFalse(self.edges("citation"))
        self.data[book] = (header + row).encode()
        self.index()
        self.data.pop(dst)
        self.index()
        self.assertFalse(self.db.execute("SELECT 1 FROM xerj_locations").fetchone())

    def test_reviewed_json_pointers_must_match_the_two_values_in_order(self):
        book = live.graph.XERJ_LINKS
        src = links.LAB / "area/routes.json"
        dst = links.LAB / "other/old/report.md"
        data = {"routes": [{"source": "old/report.md"}, {"source": "elsewhere"},
                           {"source": "old/report.md"}]}
        self.data[src] = raw = json.dumps(data, indent=2).encode()
        self.data[dst] = b"Results"
        header = "\t".join(live.graph.XERJ_COLUMNS) + "\n"
        locations = "4@/routes/0/source,10@/routes/2/source"
        row = ("b"*32 + "\tcitation\tarea/routes.json\tother/old/report.md\told/report.md\t"
               + locations + "\t" + digest(raw) + "\t-\tshared report\n")
        self.data[book] = (header + row).encode()
        self.index()
        route, = live.graph.trace(self.db, str(dst), False, 1, ["citation"], 1)
        self.assertIn("L4 /routes/0/source, L10 /routes/2/source", route)
        for bad in ("4,10", "-", "4@/routes/2/source,10@/routes/0/source",
                    "4@/routes/0/source,10@/routes/1/source"):
            self.data[book] = (header + row.replace(locations, bad)).encode()
            self.index()
            self.assertFalse(self.edges("citation"))
        self.data[book] = (header + row).encode()
        self.index()
        self.data.pop(book)
        self.index()
        self.assertFalse(self.db.execute("SELECT 1 FROM xerj_locations").fetchone())

    def test_comparisons_need_both_hashes_and_never_become_transfers(self):
        book = live.graph.XERJ_LINKS
        src = links.LAB / "area/notes.md"
        dst = links.LAB / "other/raw.json"
        self.data[src], self.data[dst] = b"score", b"{}"
        header = "\t".join(live.graph.XERJ_COLUMNS) + "\n"
        row = ("a"*32 + "\tnumeric_match\tarea/notes.md\tother/raw.json\t-\t1\t"
               + digest(self.data[src]) + "\t" + digest(self.data[dst]) + "\tscore\n")
        self.data[book] = (header + row + row.replace("numeric_match", "research_transfer")).encode()
        self.index()
        self.assertEqual(self.edges("numeric_match"), {(src, dst)})
        self.assertFalse(self.edges("research_transfer"))
        self.data[book] = (header + row.replace("numeric_match", "protocol_comparison")).encode()
        self.index()
        self.assertFalse(self.edges("numeric_match"))
        for file in (src, dst):
            orig = self.data[file]
            self.data[file] += b" "
            self.index()
            self.assertFalse(self.edges("protocol_comparison"))
            self.data[file] = orig
            self.index()
            self.assertEqual(self.edges("protocol_comparison"), {(src, dst)})
        self.data.pop(dst)
        self.index()
        self.assertFalse(self.edges("protocol_comparison"))

    def test_singular_source_content_and_binary_formats_are_distinct(self):
        parent = self.home / "parent.holo"
        self.data[parent] = seal([1, 2, 3])
        self.data[self.src] = seal(dict(source={"reader.py": digest(self.data[self.driver])},
                                        parent=digest(self.data[parent]), state=digest(b"data")))
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(self.src, parent)})
        self.assertEqual(self.edges("holo_input"), {(self.src, self.driver)})
        clone = self.home / "copy.holo"
        self.data[clone] = self.data[parent]
        self.index()
        self.assertFalse(self.edges("hash_ref"))
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='ambiguous file hash'").fetchone())
        self.data[parent] = b"HFS4\x04\0\0\0payload"
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(self.src, clone)})
        self.data[clone] = b"HFS5\0\0\0\0\x05\0\0\0payload"
        self.index()
        self.assertFalse(self.edges("hash_ref"))
        self.assertEqual(sorted(self.db.execute(
            "SELECT detail FROM gaps WHERE reason='binary holo requires native audit'")),
            [("HFS4",), ("HFS5",)])
        self.data[parent] = b"HFS5truncated"
        self.index()
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='invalid holo record'").fetchone())

    def test_holo_manifest_never_inherits_a_same_hash_sibling(self):
        sums = self.home / "SHA256SUMS"
        copy = self.home / "other.holo"
        self.data[self.src] = self.data[copy] = seal({})
        row = (digest(self.data[self.src]) + "  reader.holo\n").encode()
        self.data[sums] = row
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(sums, self.src)})
        self.data.pop(self.src)
        self.index()
        self.assertFalse(self.edges("hash_ref"))
        self.data[self.src] = self.data[copy]
        for bad in (row + row, *(row.replace(b"reader", prefix + b"reader") for prefix in
                                 (b"../", b"part/../", b"/", b"part//", b"C:/", b"part\\"))):
            self.data[sums] = bad
            self.index()
            self.assertFalse(self.edges("hash_ref"))
            self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='invalid holo manifest'").fetchone())

    def test_nested_manifest_upgrades_recheck_unchanged_bytes_and_expire_old_edges(self):
        sums = self.home / "SHA256SUMS"
        nested = self.home / "sessions/reader.holo"
        self.data[nested] = self.data[self.src] = seal({})
        sha = digest(self.data[nested])
        self.data[sums] = (sha + "  reader.holo\n" + sha + "  sessions/reader.holo\n").encode()
        # Simulate a v14 index in which a nested row invalidated the whole manifest.
        with patch.object(links, "sums"), patch.object(live, "VERSION", "14"):
            self.index()
        self.database_upgrade()
        self.assertEqual(self.edges("hash_ref"), {(sums, nested), (sums, self.src)})
        self.data.pop(nested)
        self.index()
        self.assertEqual(self.edges("hash_ref"), {(sums, self.src)})
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='receipt input drift'").fetchone())

    def database_upgrade(self):
        self.db.commit()
        with patch.object(live, "inventory", return_value=("abc", {}, self.old)), \
             patch.object(live, "boundary"), patch.object(live, "db_token", return_value=""), \
             patch.object(live, "index", wraps=live.index) as run:
            self.assertTrue(live.refresh(self.db))
            self.assertTrue(run.call_args.args[2])
            self.assertFalse(live.refresh(self.db))
        self.assertEqual(dict(self.db.execute("SELECT * FROM meta"))["live"], live.VERSION)

    def test_sealed_paths_only_with_deltas_and_identical_bytes(self):
        sha = digest(self.data[self.driver])
        self.data[self.home / "unrelated.py"] = self.data[self.driver]
        sibling = self.home.parent / "code.lean"
        self.data[sibling] = b"example : True := trivial"
        self.data[self.src] = seal(dict(sources={"reader.py": sha}, runtime={"../code.lean": digest(self.data[sibling])},
                                        state=sha, data={"code.lean": digest(self.data[sibling])}))
        self.data[links.LAB / "other/file.holo"] = self.data[self.src]
        self.index()
        self.assertEqual(self.edges("holo_input"), {(self.src, self.driver), (self.src, sibling)})
        self.assertFalse(self.edges("hash_ref"))
        old = self.data.pop(self.driver)
        self.index()
        self.assertEqual(self.edges("holo_input"), {(self.src, sibling)})
        self.assertEqual(self.db.execute("SELECT detail FROM gaps WHERE reason='holo pin drift'").fetchone(),
                         (str(self.driver),))
        self.data[self.driver] = old
        self.index()
        self.assertIn((self.src, self.driver), self.edges("holo_input"))
        self.assertFalse(self.db.execute("SELECT 1 FROM gaps WHERE reason='holo pin drift'").fetchone())
        self.data[self.src] = self.data[self.src].replace(b"reader.py", b"other.py")
        self.index()
        self.assertFalse(self.edges("holo_input"))
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='invalid holo record'").fetchone())

    def test_redirected_names_and_non_file_hashes(self):
        sha = digest(self.data[self.driver])
        self.data[self.src] = seal(dict(sources={name: sha for name in
            ("/reader.py", "./reader.py", "x/../reader.py", "../../../../../../other", "bad\\name")},
            runtime={"reader.py": "bogus"}, pre_digest=sha))
        self.index()
        self.assertFalse(self.edges("holo_input"))
        self.assertEqual(self.db.execute("SELECT count(*) FROM gaps WHERE reason='invalid holo input'").fetchone()[0], 6)
        with self.assertRaises(ValueError):
            links.coordinates(b'{"x":1,"x":2}')

    def test_previous_version_is_never_a_live_dependency(self):
        old = b"previous"
        self.data[self.src] = seal(dict(sources={"reader.py": digest(old)}))
        self.data[links.REGISTRY] = json.dumps(dict(history=[dict(
            record=research.relative(self.src), record_sha256=digest(self.data[self.src]),
            path=research.relative(self.driver), sha256=digest(old), revision="1"*40)])).encode()
        with patch.object(live.graph, "git", side_effect=[b"8", old]):
            self.index()
        self.assertFalse(self.edges("holo_input"))
        self.assertEqual(self.db.execute("SELECT revision FROM holo_history").fetchone(), ("1"*40,))
        self.data.pop(links.REGISTRY)
        self.index()
        self.assertFalse(self.db.execute("SELECT 1 FROM holo_history").fetchone())
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='holo pin drift'").fetchone())

    def test_historical_transfer_verifies_both_versions_and_never_becomes_live(self):
        study = links.LAB / "FORMULA/study/VERDICT.md"
        report = self.home / "REPORT.md"
        self.data.update({study: b"new verdict", report: b"unchanged report"})
        old = {study: b"old verdict", self.driver: b"first driver"}
        self.data[self.src] = seal(dict(original=digest(old[self.driver])))
        roles = dict(study=study, report=report, record=self.src, original=self.driver)
        pins = {k: dict(path=research.relative(p), sha256=digest(old.get(p, self.data[p])))
                for k, p in roles.items()}
        snapshot = dict(revision="b" * 40, successor="c" * 40,
                        replacements={k: digest(self.data[roles[k]]) for k in ("study", "original")})
        card = dict(id="fixture", questions=[57], method="MERA", topics="graph", finding="sample",
                    limit="toy", pins=pins, evidence=["record"], snapshot=snapshot,
                    bindings=[["record", "original", "original"]])
        self.data[links.REGISTRY] = json.dumps(dict(transfers=[card])).encode()
        versions = {snapshot["revision"]: old, snapshot["successor"]: self.data.copy()}

        def git(cmd, mode, name):
            revision, path = name.split(":", 1)
            data = versions[revision][Path(path)]
            return str(len(data)).encode() if mode == "-s" else data

        def search():
            return next(research.transfers(self.db, "Q57", cli.valid))

        with patch.object(live.graph, "git", git):
            self.index()
            self.assertFalse(self.edges("research_transfer"))
            self.assertEqual(self.edges("historical_research_transfer"), {(report, study)})
            self.assertIn("historical transfer", search())
            self.assertFalse(links.current(card, lambda p, h: digest(self.data[p]) == h))
            self.assertIn(snapshot["revision"], next(live.graph.trace(
                self.db, str(self.driver), False, 1, ["historical_transfer_input"], 1)))
            with patch.object(live.graph, "git", side_effect=OSError):
                self.assertIn("recheck", search())
            with patch.object(live.graph, "git", return_value=b"8"):
                self.assertIn("recheck", search())
            self.data[study] = b"later edit"
            self.assertIn("recheck", search())
            with self.assertRaisesRegex(ValueError, "Stale transfer"):
                list(live.graph.trace(self.db, str(report), True, 1, ["historical_transfer_evidence"], 1))
            self.index()
            self.assertFalse(self.edges("historical_transfer_input"))
            self.assertFalse(self.edges("historical_research_transfer"))

    def test_transfer_invalidates_if_any_reviewed_file_changes(self):
        study = links.LAB / "FORMULA/study/VERDICT.md"
        report = self.home / "REPORT.md"
        self.data[study] = b"existing verdict"
        self.data[report] = b"observations"
        self.data[self.src] = seal(dict(graphs=digest(self.data[self.driver])))
        roles = dict(study=study, report=report, record=self.src, graphs=self.driver)
        pins = {k: dict(path=research.relative(p), sha256=digest(self.data[p])) for k,p in roles.items()}
        card = dict(id="fixture", questions=[57], method="MERA", topics="graph", finding="one result", limit="toy only",
                    pins=pins, evidence=["record"], bindings=[["record", "graphs", "graphs"]])
        self.data[links.REGISTRY] = json.dumps(dict(transfers=[card])).encode()
        self.index()
        def results():
            return list(research.transfers(self.db, "Q57", cli.valid, "FORMULA"))
        self.assertIn("toy only", results()[0])
        self.assertEqual(self.edges("research_transfer"), {(report, study)})
        self.assertEqual(self.edges("transfer_input"), {(self.src, self.driver)})
        self.assertEqual(self.edges("transfer_evidence"), {(report, self.src)})
        self.data[self.driver] = b"changed"
        self.assertIn("recheck", results()[0])
        with self.assertRaisesRegex(ValueError, "Stale transfer"):
            list(live.graph.trace(self.db, str(report), True, 1, ["research_transfer"], 1))
        self.index()
        for kind in links.TRANSFER_KINDS:
            self.assertFalse(self.edges(kind))
        self.assertIn("recheck", results()[0])
        pins["graphs"]["sha256"] = digest(self.data[self.driver])
        self.data[links.REGISTRY] = json.dumps(dict(transfers=[card])).encode()
        self.index()
        self.assertFalse(self.edges("research_transfer"))
        self.assertIn("incorrect transfer binding", self.db.execute(
            "SELECT detail FROM gaps WHERE reason='unverified transfer'").fetchone()[0])
