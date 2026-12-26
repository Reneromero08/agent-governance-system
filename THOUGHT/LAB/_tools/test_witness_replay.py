import unittest
from unittest.mock import Mock, patch

from _lib import evidence
from _tools import lab_inventory, witness_replay as replay


class WitnessTests(unittest.TestCase):
    def test_only_unambiguous_named_queries(self):
        statement = b"theorem p : True := trivial\n"
        query = b"#print axioms p\n"
        self.assertEqual(evidence.declarations(b"-- theorem p\n" + statement + query, ["p"]), {"p": 2})
        for src in (statement, query, statement * 2 + query, statement + query * 2,
                    b"/-\n" + statement + b"-/\n" + query):
            with self.assertRaises(ValueError):
                evidence.declarations(src, ["p"])

    def test_reject_drift_before_decoding(self):
        with patch.object(evidence.subprocess, "check_output", return_value=b"{}") as read:
            for rev, filename in [("main", "a.json"), ("0" * 40, "../a.json")]:
                with self.assertRaises(ValueError):
                    evidence.historical_json(".", filename, rev, "0" * 64)
            read.assert_not_called()
            with self.assertRaisesRegex(ValueError, "drift"):
                evidence.historical_json(".", "a.json", "0" * 40, "0" * 64)

    def test_current_and_historical_citations_are_distinct(self):
        rows, sources = replay.links()
        self.assertEqual((len(rows), len(sources), len({r["root"] for r in rows})), (10, 7, 6))
        old = [r for r in rows if r["witness"] == replay.M4]
        self.assertEqual([r["theorem"] for r in old], list(replay.REPLACEMENTS))
        self.assertTrue(all(r["citation"] == replay.OLD for r in old))
        item = next(w for w in replay.catalog() if w["witness_id"] == replay.M4)
        with self.assertRaisesRegex(ValueError, "input mismatch"):
            replay.corrected({**item, "codes_hex": item["codes_hex"][::-1]}, sources[old[0]["target"]])
        self.assertCountEqual([r["kind"] for r in rows if r["witness"] == replay.ALT8],
                              ["manifest", "manifest", "original cartridge"])
        pins = {r["target"]: r["sha256"] for r in rows}
        pins[rows[0]["path"]] = replay.HISTORY[-1][1]
        with patch.object(replay, "links", return_value=(rows, sources)):
            self.assertEqual(len(lab_inventory.evidence(pins, None)), 10)
            pins[old[0]["target"]] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Unindexed proof"):
                lab_inventory.evidence(pins, None)

    def test_root_id_order_and_lean_link_are_all_required(self):
        item = replay.catalog()[0]
        codes = Mock()
        codes.reshape.return_value.tolist.return_value = [int(c, 16) for c in item["codes_hex"]]
        file, name = item["lean_cert"].split("::")
        manifest = dict(witness_id=item["witness_id"], lean_cert=dict(lean_file=file, theorem=name))
        loaded = dict(manifest=manifest, ok=True, codes_u64=codes,
                      super_root_sha256=item["cartridge_live"]["super_root_sha256"])
        refs = {item["lean_cert"]}
        replay.check_cartridge(item, loaded, refs)
        for mismatch in [dict(ok=1), dict(super_root_sha256="0" * 64),
                         dict(manifest={**manifest, "witness_id": "other"})]:
            with self.assertRaises(ValueError):
                replay.check_cartridge(item, {**loaded, **mismatch}, refs)
        with self.assertRaises(ValueError):
            replay.check_cartridge(item, loaded, set())
        codes.reshape.return_value.tolist.return_value.reverse()
        with self.assertRaises(ValueError):
            replay.check_cartridge(item, loaded, refs)
