"""Exercise private call bindings on generated pytest data only."""
import hashlib
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import call_overlay as overlay, graph_search as engines, impact
else:
    import call_overlay as overlay
    import graph_search as engines
    import impact


NAME = "THOUGHT/LAB/CAT_CAS/active/example/input.py"
HOT = {NAME: hashlib.sha256(b"old").hexdigest()}


def test_retry_includes_old_unpublished_additions_and_local_rules(tmp_path):
    path = tmp_path / "graph.db"
    rules = "THOUGHT/LAB/new/.gitignore"
    web = "THOUGHT/LAB/new/map.html"
    now = 7000 * 10**9
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE stamps(path,mtime,ctime,size);
            CREATE TABLE meta(key,value);
            INSERT INTO meta VALUES('generation','gen');
            CREATE TABLE files(path,sha);
            CREATE TABLE gitlinks(path,sha);
        """)
        for name in (NAME, rules, web, "ignored/.gitignore", "THOUGHT/LAB/table.json"):
            db.execute("INSERT INTO stamps VALUES (?,0,?,8)", (name, now - 1500 * 10**9))
            db.execute("INSERT INTO files VALUES (?, 'sha')", (name,))
    live = SimpleNamespace(DB=path, graph=SimpleNamespace(readonly=sqlite3.connect))
    state = {"updated": 5000}
    with patch.object(engines.time, "time_ns", return_value=now), \
         patch.object(engines, "read_state", return_value={"calls": state}):
        hot = {}
        before = engines.snapshot(live, hot=hot)
        assert hot == {}
        state["deferred"] = 6900
        assert engines.snapshot(live, hot=hot) == before
        assert set(hot) == {NAME, rules, web}
    generated = engines.source_rules(hot)
    assert b".gitignore" not in generated and web.encode() in generated
    assert engines.capture_cutoff({"deferred": 1, "updated": 1}, now) > 0


def test_conflict_priority_preserves_order_and_never_reintroduces_moved_path():
    hot = {"a": 1, "b": 2, "c": 3}
    engines.prioritize(hot, "gone")
    assert list(hot) == ["a", "b", "c"]
    engines.prioritize(hot, "b")
    assert list(hot.items()) == [("b", 2), ("a", 1), ("c", 3)]


def test_pending_older_edits_stay_pinned_until_publication_without_changing_key(tmp_path):
    path = tmp_path / "manifest.db"
    edited = "THOUGHT/LAB/EIGEN_HOLO/proof.lean"
    deleted = "THOUGHT/LAB/_tools/retired.py"
    outside = "other/source.py"
    doc = "THOUGHT/LAB/report.md"
    files = {edited: "next", NAME: HOT[NAME], outside: "next", doc: "changed"}
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE file_hashes(rel_path, sha256)")
        db.executemany("INSERT INTO file_hashes VALUES(?,?)",
                       [(edited, "previous"), (NAME, HOT[NAME]), (deleted, "removed"),
                        (outside, "previous"), (doc, "previous")])
        db.commit()
        live = SimpleNamespace(CBM=path, graph=SimpleNamespace(
            readonly=lambda p: sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)))
        key = engines.call_key(live, files, {})
        assert key == engines.call_generation(files, {}, {doc})
        for expected in ({**HOT, edited: "next"}, HOT):
            with patch.object(engines, "snapshot", return_value=("g", files, {})) as snap:
                snap.side_effect = lambda _, hot: (hot.update(HOT) or ("g", files, {}))
                generation, _, _, hot = engines.call_inputs(live)
            assert hot == expected and generation == key
            db.execute("UPDATE file_hashes SET sha256='next' WHERE rel_path=?", (edited,))
            db.commit()
    finally:
        db.close()


@pytest.mark.parametrize("lane", ["_lib", "_tools", "QCAT_HOLO", "EIGEN_HOLO", "new lane"])
def test_every_lab_lane_freezes_only_known_names_and_bytes(lane, tmp_path):
    name = f"THOUGHT/LAB/{lane}/old.py"
    source = tmp_path / name
    source.parent.mkdir(parents=True)
    source.write_bytes(b"old")
    known = {name: HOT[NAME]}
    rules = engines.source_rules(known).splitlines()
    assert b"/THOUGHT/LAB/**/*.py" in rules and ("!/" + name).encode() in rules
    with overlay.bindings(tmp_path, tmp_path / "cache", known, impact.InputScan(tmp_path)) as mounts:
        source.write_bytes(b"new")
        assert Path(mounts[1]).read_bytes() == b"old"
        assert mounts[2] == str(source)
    assert engines.call_generation(known, {}) != engines.call_generation({name: "new"}, {})


def test_recent_inputs_are_exact_and_include_new_drafts():
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE stamps(path,mtime,ctime)")
        rows = [(NAME, 10, 0), (NAME + ".lean", 0, 11), ("other.py", 11, 11),
                (NAME + ".json", 11, 11), (NAME + ".c", 9, 9), (NAME + ".sh", 11, 11)]
        db.executemany("INSERT INTO stamps VALUES(?,?,?)", rows)
        files = {name: name for name, *_ in rows[:-1]}
        assert overlay.recent(db, files, 10) == {NAME: NAME, NAME + ".lean": NAME + ".lean"}
    finally:
        db.close()


def test_read_only_binding_stays_fixed_during_edit_and_releases_on_failure(tmp_path):
    source = tmp_path / NAME
    source.parent.mkdir(parents=True)
    source.write_bytes(b"old")
    with pytest.raises(TimeoutError):
        with overlay.bindings(tmp_path, tmp_path / "cache", HOT, impact.InputScan(tmp_path)) as mounts:
            flag, slot, dest = mounts
            assert flag == "--ro-bind" and dest == str(source)
            source.write_bytes(b"new")
            assert Path(slot).read_bytes() == b"old"
            raise TimeoutError
    assert Path(slot).stat().st_size == 0 and source.read_bytes() == b"new"


def test_lagging_watcher_never_starts_native_worker(tmp_path):
    source = tmp_path / NAME
    source.parent.mkdir(parents=True)
    source.write_bytes(b"new")
    (tmp_path / "cache").mkdir()
    with patch.object(engines, "ROOT", tmp_path), patch.object(engines, "STATE", tmp_path), \
         patch.object(engines, "write_call_policy"), patch.object(engines, "run_calls") as run:
        with pytest.raises(overlay.InputMoved) as conflict:
            engines.call_index({}, b"", hot=HOT, deadline=1)
        assert conflict.value.args == (NAME,)
        with pytest.raises(ValueError, match="gitlink"):
            engines.call_index({"THOUGHT/LAB": "pin"}, b"", hot=HOT, deadline=1)
        run.assert_not_called()


def test_links_and_escaping_paths_are_rejected(tmp_path):
    source = tmp_path / NAME
    source.parent.mkdir(parents=True)
    target = tmp_path / "outside"
    target.write_bytes(b"old")
    source.symlink_to(target)
    for name in (NAME, NAME + "/../../escape.py", "AGENTS.md"):
        with pytest.raises(ValueError):
            with overlay.bindings(tmp_path, tmp_path / "cache", {name: HOT[NAME]},
                                  impact.InputScan(tmp_path)):
                pytest.fail("unsafe binding accepted")
    assert target.read_bytes() == b"old"
