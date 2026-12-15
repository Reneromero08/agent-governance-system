"""Exercise the offline release checks and packet limits with in-memory controls.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: ensure a changed answer, missing case or incomplete recovery cannot pass the release checks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full result verification and finite regression tests
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight live bus words and 88 reserved words
TAPE-NATIVE LOOP: run the selected solver, verify the answer, and check restoration before proceeding
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_v16.py
HARDWARE DEPENDENCY: Python 3.11 or newer, standard library only
"""

from copy import deepcopy
import struct
import unittest

import v16
import v16_verify as check


class ReleaseTests(unittest.TestCase):
    def test_saved(self):
        self.assertTrue(check.verify()["verified"])

    def test_results(self):
        original = check.read("v16_release.json")
        for path, value in (
            (("sources", "v16.py"), "0"*64),
            (("builds", "standard", "rollback"), "hybrid"),
            (("builds", "wide", "images", "native", "to_tape"), 0),
            (("regressions", "standard", "selected", 1), 153),
            (("regressions", "standard", "replies", 0, 3), "0"*64),
            (("regressions", "wide", "replies", -1, 2), "0"*64),
            (("recovery", "host_accepted"), 1),
            (("recovery", "rows", 1, "changed"), 42),
            (("panels", "chains", "continuous", "op60_fresh", "reply", "steps"), 999999),
            (("panels", "queue", "positive", -1, "frame"), "0"*64),
            (("panels", "solver", "nested"), 0),
            (("panels", "scale", "cases", -1, "frame"), "0"*64),
            (("panels", "op56", "medians", "all", "verified"), 100.0),
        ):
            with self.subTest(path=path):
                doc = deepcopy(original)
                obj = doc
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    check.verify(doc)

    def test_header(self):
        pkt = struct.pack("<8s4I32s2I", b"HOLO140\0", 1, 42, 1, 0, bytes(32), 17, 0)
        self.assertEqual(v16.packet_header(pkt), (42, 17, "00"*32))
        for index in (0, 8, 12, 16, 20, 60):
            edit = bytearray(pkt)
            edit[index] ^= 1
            with self.assertRaises(ValueError):
                v16.packet_header(edit)
        for bad in (b"", pkt[:-1], pkt+b"\0"):
            with self.assertRaises(ValueError):
                v16.packet_header(bad)

    def test_registry_reply(self):
        import base64
        import zlib
        archive = check.read("scale_archive.json")["streams"]
        raw = zlib.decompress(base64.b64decode(archive["boots/v151_op42_registry"]))
        changed = check.registry(raw, check.LEAVES)
        self.assertNotEqual(changed, raw)
        with self.assertRaises(ValueError):
            check.registry(changed, check.LEAVES)
        with self.assertRaises(ValueError):
            check.registry(raw+raw, check.LEAVES)


if __name__ == "__main__":
    unittest.main()
