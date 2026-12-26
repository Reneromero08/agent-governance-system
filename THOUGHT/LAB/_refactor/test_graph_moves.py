"""Move inputs only in isolated fixtures. No worker needs the user's indexes."""
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import graph_search as graph, live_graph
else:
    import graph_search as graph
    import live_graph


@pytest.fixture
def watcher(tmp_path, monkeypatch):
    monkeypatch.setattr(graph, "ROOT", tmp_path)
    monkeypatch.setattr(graph, "memory_pressure", lambda: None)
    monkeypatch.setattr(graph, "worker_peak", lambda name: 0)
    live = SimpleNamespace(DB=tmp_path / "graph.db", graph=live_graph.graph)
    with closing(sqlite3.connect(live.DB)) as db, db:
        db.execute("CREATE TABLE files(path TEXT PRIMARY KEY, sha)")
        db.execute("INSERT INTO files VALUES ('old.py','old')")
    return live


def test_wait_ignores_unrelated_publications_and_is_bounded(watcher):
    def advance(seconds):
        with closing(sqlite3.connect(watcher.DB)) as db, db:
            db.execute("INSERT OR REPLACE INTO files VALUES ('other.py','new')")
            if sleep.call_count == 2:
                db.execute("UPDATE files SET path='new.py' WHERE path='old.py'")
    with patch.object(graph.time, "sleep", side_effect=advance) as sleep:
        assert graph.watcher_advanced(watcher, "old.py", "old")
        assert sleep.call_count == 2
    with patch.object(graph.time, "sleep") as sleep:
        assert not graph.watcher_advanced(watcher, "new.py", "old")
        assert sleep.call_count == 20


def test_calls_retry_with_new_rules_and_new_paths_only(watcher):
    before = ("a", {}, b"before", {"gone.py": "sha"})
    after = ("b", {"vendor": "pin"}, b"after", {"new.py": "sha"})
    with patch.object(graph, "call_inputs", side_effect=[before, after]), \
         patch.object(graph, "call_index", side_effect=[graph.call_overlay.InputMoved("gone.py"),
                                                        {"nodes": 8}]) as run, \
         patch.object(graph, "record") as record:
        graph.refresh_calls(watcher, {"generation": "original"})
    assert run.call_args.args == (after[1], after[2])
    assert run.call_args.kwargs["hot"] == after[3]
    assert [c.args[1]["generation"] for c in record.call_args_list] == ["original", "b"]


def test_cold_rename_during_calls_triggers_one_catchup(watcher):
    with patch.object(graph, "call_inputs", side_effect=[("a", {}, b"a", {}), ("b", {}, b"b", {})]), \
         patch.object(graph, "call_index", return_value={"nodes": 5}) as run, \
         patch.object(graph, "record") as record:
        graph.refresh_calls(watcher, {})
    assert run.call_count == 2
    assert [c.args[1]["generation"] for c in record.call_args_list] == ["a", "b"]


def test_semantic_parent_move_and_replacement_are_never_silent(tmp_path, watcher):
    folder = tmp_path / "one"
    folder.mkdir()
    path = folder / "a.py"
    path.write_bytes(b"x\r\n")
    files = {"one/a.py": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert graph.semantic_text(path, files) == "x\n"
    moved = folder.rename(tmp_path / "two")
    with pytest.raises(graph.call_overlay.InputMoved, match="one/a.py"):
        graph.semantic_stats(None, files, {".py"}, tmp_path, {}, [])
    with pytest.raises(graph.call_overlay.InputMoved):
        graph.semantic_text(path, files)
    moved.rename(folder)
    path.write_bytes(b"y\r\n")
    with pytest.raises(graph.call_overlay.InputMoved):
        graph.semantic_text(path, files)
    with patch.object(Path, "read_bytes", side_effect=PermissionError), pytest.raises(RuntimeError):
        graph.semantic_text(path, files)


def test_semantic_capture_keeps_order_and_binds_text_to_starting_hash(tmp_path, watcher):
    data = {"a.py": b"a", "b/note.md": b"x\r\n", "c.py": b"c", "d.py": b"d"}
    files = {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}
    (tmp_path / "b").mkdir()
    for name, value in data.items():
        (tmp_path / name).write_bytes(value)
    pinned = graph.capture_semantic(files, {"b/note.md": 3, "d.py": 1}, 3)
    (tmp_path / "b").rename(tmp_path / "moved")
    (tmp_path / "d.py").write_bytes(b"e")
    paths = graph.semantic_paths(files, {".py", ".md"}, frozen=pinned)
    assert [graph.semantic_text(p, files, pinned) for p in paths] == ["a", "x\n", "c", "d"]
    with pytest.raises(graph.call_overlay.InputMoved):
        graph.capture_semantic(files, {"d.py": 1}, 3)
    with pytest.raises(graph.call_overlay.InputMoved):
        graph.capture_semantic(files, {"a.py": 0}, 3)
    (tmp_path / "c.py").write_bytes(b"z")
    with pytest.raises(graph.call_overlay.InputMoved):
        graph.semantic_text(tmp_path / "c.py", files, pinned)
    (tmp_path / "link.py").symlink_to(tmp_path / "a.py")
    with pytest.raises(ValueError):
        graph.capture_semantic({"link.py": files["a.py"]}, {"link.py": 1}, 3)


def test_semantic_recent_set_is_scoped_to_snapshot_and_supported_inputs(watcher):
    with closing(sqlite3.connect(watcher.DB)) as db, db:
        db.executescript("""CREATE TABLE stamps(path,size,mtime,ctime);
            CREATE TABLE meta(key,value);
            INSERT INTO meta VALUES ('generation','here');
            CREATE TABLE gitlinks(path,sha);""")
        for name in ["THOUGHT/LAB/a.md", "THOUGHT/LAB/b.bin", "elsewhere.py"]:
            db.execute("INSERT INTO files VALUES (?, 'sha')", (name,))
            db.execute("INSERT INTO stamps VALUES (?, 2, 0, ?)", (name, graph.time.time_ns()))
    hot = {}
    graph.snapshot(watcher, semantic_hot=hot, extensions=[".py", ".md"])
    assert hot == {"THOUGHT/LAB/a.md": 2}


@pytest.mark.parametrize("again", [True, False])
def test_semantic_retry_keeps_original_slot_until_success(watcher, again):
    old = {"slot": 0, "generation": "original"}
    fresh = {"new.py": "sha"}
    answer = {"moved": "new.py"} if again else {"slot": 1, "extensions": [".py"]}
    with patch.object(graph, "snapshot", return_value=("b", fresh, {})), \
         patch.object(graph, "sem_run", side_effect=[{"moved": "gone.py"}, answer]) as run, \
         patch.object(graph, "record") as record:
        result = graph.semantic_batch(watcher, "a", {"gone.py": "sha"}, old, None)
    assert run.call_args.args[0] == {"slot": 0, "files": fresh}
    if again:
        assert result is None
        assert record.call_args.args[1]["slot"] == 0
        assert record.call_args.args[1]["generation"] == "original"
    else:
        assert result == (graph.semantic_generation(fresh, answer, "b"), answer)
        record.assert_not_called()


def test_xerj_parent_rename_retires_old_id_and_excerpt(tmp_path, watcher):
    old, new = "one/doc.md", "two/doc.md"
    path = tmp_path / old
    path.parent.mkdir()
    path.write_bytes(b"evidence")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    path.parent.rename(tmp_path / "two")
    with patch.object(graph, "snapshot", return_value=("b", {new: sha}, {})):
        batch = graph.document_batch(watcher, "a", {old: sha}, {}, {})
    key = graph.document_generation({new: sha})
    assert batch == graph.document_batch(watcher, key, {new: sha}, {}, {})
    _, keep, rows = batch
    with closing(sqlite3.connect(":memory:")) as db, patch.object(graph, "record"), \
         patch.object(graph, "docs_run", return_value=1) as run:
        db.execute("CREATE TABLE documents(path PRIMARY KEY,sha)")
        db.execute("CREATE VIRTUAL TABLE excerpts USING fts5(path,sha UNINDEXED,text)")
        db.execute("INSERT INTO documents VALUES (?,?)", (old, sha))
        db.execute("INSERT INTO excerpts VALUES (?,?,?)", (old, sha, "doc\nevidence"))
        graph.sync_documents(db, keep, {old: sha}, {old: sha}, rows, {}, None)
        run.assert_called_once_with(dict(rows=rows, removed=[old], expected=1))
        assert db.execute("SELECT * FROM excerpts").fetchall() == rows
