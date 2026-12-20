import hashlib
import json

import pytest

from _refactor import graph_audit as a


@pytest.mark.parametrize("digest,dst", a.D07_COPIES.items())
def test_exact_copy_only(digest, dst):
    data = (a.graph.ROOT / dst).read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    expected = a.d07.LANE / "screens/example/generated_source" / dst.name
    src = expected.parent / a.d07.MANIFEST
    ptr = f"/files/{dst.name}/sha256"
    item = a.d07.stamp(data)

    def lookup(path, pin):
        if path == src and pin == "caller":
            return json.dumps({"files": {dst.name: item}}).encode()
        if path == dst and pin == digest:
            return data

    assert a.d07_copy(src, ptr, digest, expected, "caller", lookup) == str(dst)
    assert not a.d07_copy(src, ptr, digest, expected, "stale", lookup)
    assert not a.d07_copy(src, ptr, digest, dst.with_name("other"), "caller", lookup)
    assert not a.d07_copy(src, ptr, "0" * 64, expected, "caller", lookup)
    item["size_bytes"] += 1
    assert not a.d07_copy(src, ptr, digest, expected, "caller", lookup)


def test_inferred_path_without_receipt_fields():
    import sqlite3
    from contextlib import closing

    src = a.d07.directory("offset2_handoff_decay_discovery") / "generated_source" / a.d07.MANIFEST
    dst = a.d07.BASE / "relation_spatial_live_controller.py"
    ptr = f"/files/{dst.name}/sha256"
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(a.graph.SCHEMA + "CREATE TABLE pins(path,sha,ptr);")
        for path in (src, dst):
            db.execute("INSERT INTO files VALUES(?,?,?,1,0)",
                       (str(path), a.graph.digest(path), (a.graph.ROOT / path).stat().st_size))
        db.execute("INSERT INTO pins VALUES(?,?,?)", (str(src), a.graph.digest(dst), ptr))
        db.execute("INSERT INTO gaps VALUES(?,0,'ambiguous file hash',?)", (str(src), ptr))
        a.decorate(db, "hash_ref")
        assert db.execute("SELECT dst,basis FROM additions").fetchall() == [(str(dst), "content_copy")]
