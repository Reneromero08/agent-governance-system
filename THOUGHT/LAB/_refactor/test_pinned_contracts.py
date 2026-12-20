"""Exercise structural and local model checks without loading any weights."""
from _refactor import check_pinned_contracts as guard


def test_offline_partial_and_present(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(guard, "REPO", tmp_path)
    monkeypatch.setattr(guard, "THOUGHT", tmp_path)
    monkeypatch.setattr(guard, "REFACTOR_DIR", tmp_path)
    for anchor in guard.PINNED_ANCHOR_DIRS:
        (tmp_path / anchor).mkdir(parents=True)
    index = tmp_path / "PINNED_CONTRACT_REFS.json"
    assert guard.main(["--refresh"]) == 0
    assert "Qwen OFFLINE" in capsys.readouterr().out
    before = index.stat().st_mtime_ns
    assert guard.main([]) == 0
    assert guard.main(["--require-local"]) == 1
    student, cassette = [tmp_path / p for p in guard.PINNED_PATHS[:2]]
    student.mkdir()
    cassette.touch()
    assert guard.main([]) == 1
    for name in ("model.safetensors", "tokenizer.json", "config.json"):
        (student / name).write_bytes(b"fixture")
    cassette.write_bytes(b"fixture")
    assert guard.main(["--require-local"]) == 0
    (tmp_path / "example.md").write_text(guard.SEARCH_NEEDLES[0])
    assert guard.main([]) == 1
    assert index.stat().st_mtime_ns == before


def test_absent_anchor_is_always_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(guard, "REPO", tmp_path)
    monkeypatch.setattr(guard, "THOUGHT", tmp_path)
    monkeypatch.setattr(guard, "REFACTOR_DIR", tmp_path)
    assert guard.main(["--refresh"]) == 1
    assert "MISSING_PINNED_ANCHOR" in capsys.readouterr().out
    assert not (tmp_path / "PINNED_CONTRACT_REFS.json").exists()
