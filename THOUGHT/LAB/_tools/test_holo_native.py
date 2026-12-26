from collections import Counter
from contextlib import closing
from hashlib import sha256
import sqlite3

import pytest

from _lib.verification import holo
from _refactor.repo_graph import SCHEMA
from _tools import compass_inventory, holo_native


def test_original_cartridges(tmp_path):
    checks = holo_native.verify(tmp_path)
    assert Counter(v["format"] for v in checks.values()) == {"HFS5": 12, "HFS4": 1}
    assert all(len(v["root"]) == 64 for v in checks.values())


def test_reject_truncated_cartridges_even_with_matching_file_pins(tmp_path):
    with holo.readers(holo_native.registry()["readers"], tmp_path) as native:
        for magic in ("HFS4", "HFS5"):
            data = magic.encode("ascii")
            (tmp_path / magic).write_bytes(data)
            with pytest.raises(ValueError, match="truncated"):
                holo.audit(tmp_path, magic, magic, sha256(data).hexdigest(), native)
            with pytest.raises(ValueError, match="Changed input"):
                holo.audit(tmp_path, magic, magic, "0" * 64, native)
            with pytest.raises(ValueError, match="Unexpected"):
                holo.audit(tmp_path, magic, "HFS6", sha256(data).hexdigest(), native)
    with pytest.raises(ValueError, match="Scratch"):
        holo._build(holo.lab_root())


def test_graph_route_preserves_audit_warning_and_expires():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SCHEMA)
        catalog = holo_native.registry()
        path, (kind, pin) = next(iter(catalog["files"].items()))
        files = {holo_native.INDEX: holo_native.PIN, path: pin, **catalog["readers"]}
        db.executemany("INSERT INTO files VALUES (?,?,1,1,0)",
                       [("THOUGHT/LAB/" + p, h) for p, h in files.items()])
        db.execute("INSERT INTO gaps VALUES (?,0,'binary holo requires native audit',?)",
                   ("THOUGHT/LAB/" + path, kind))
        row = compass_inventory.inventory(db)["inventory"][0]
        assert row["native_target"]["command"] == "native-holo"
        assert row["status"] == "inspect" and row["warnings"]
        for name in (path, next(iter(catalog["readers"])), holo_native.INDEX):
            key = "THOUGHT/LAB/" + name
            db.execute("UPDATE files SET sha='changed' WHERE path=?", (key,))
            assert "native_target" not in compass_inventory.inventory(db)["inventory"][0]
            db.execute("UPDATE files SET sha=? WHERE path=?", (files[name], key))
