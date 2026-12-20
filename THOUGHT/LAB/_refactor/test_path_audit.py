"""Portable path checks without executing archived research."""
import ast
from pathlib import Path

import pytest

from _refactor import impact, path_audit
from _refactor.local_paths import local_path


@pytest.mark.parametrize("relative", [".", "../data", "/data", r"D:\data", r"..\data", r"\\server\data"])
def test_outside_or_ambiguous_paths(tmp_path, relative):
    with pytest.raises(ValueError):
        local_path(tmp_path, relative, require_file=False)


def test_local_paths_preserve_missing_and_reject_redirects(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    file = real / "source.py"
    file.write_text("pass")
    assert local_path(tmp_path, "real/source.py") == file
    (tmp_path / "alias").symlink_to(real, target_is_directory=True)
    for invalid in ("alias/source.py", "real", "missing"):
        with pytest.raises(ValueError):
            local_path(tmp_path, invalid)
    assert local_path(tmp_path, "missing", require_file=False) == tmp_path / "missing"
    assert not (tmp_path / "missing").exists()


def test_graph_lab_root_only_from_verified_binding():
    expr = ast.parse("env_paths.lab_root() / 'EIGEN_HOLO'", mode="eval").body
    assert impact.path_value(expr, {}) is None
    assert impact.path_value(expr, {"env_paths": "lab-env"}) == impact.PREFIX / "EIGEN_HOLO"


def test_inventory_finds_paths_without_importing():
    source = b"""
raise RuntimeError("never execute")
HERE = Path(__file__).resolve().parent
LAB = HERE.parent
REPO = HERE.parent
home = '/home/example/model'
marker = next(p for p in HERE.parents if (p / '.git').exists())
# /home/example/comment
"""
    assert set(path_audit.findings(Path("lane/run.py"), source)) == {
        (5, "repo-depth"), (6, "host-literal"), (7, "git-marker")}
    assert (4, "lab-depth") in set(path_audit.findings(Path("lane/sub/run.py"), source))


def test_compatibility_route_requires_exact_reviewed_bytes():
    import hashlib
    path = Path("lane/run.py")
    source = b"root = next(p for p in here.parents if (p / '.git').exists())"
    routes = {path: hashlib.sha256(source).hexdigest()}
    assert list(path_audit.classify(path, source, routes)) == [(1, "git-marker-holo")]
    assert list(path_audit.classify(path, source + b"\n", routes)) == [(1, "git-marker")]
    assert list(path_audit.classify(Path("other.py"), source, routes)) == [(1, "git-marker")]


def test_recorded_sources_are_advisory_and_exact(monkeypatch):
    import subprocess

    digest = "a" * 64
    markers = {Path("before.py"): digest, Path("changed.py"): "b" * 64}

    def grep(args, **kwargs):
        assert "revision" in args and kwargs["cwd"] == impact.LAB
        assert set(markers.values()) <= set(args)
        return subprocess.CompletedProcess(args, 0, (digest + "\n" + digest + "\n").encode())

    monkeypatch.setattr(subprocess, "run", grep)
    assert path_audit.recorded_markers("revision", {}) == []
    assert path_audit.recorded_markers("revision", markers) == [Path("before.py")]


def test_recorded_source_search_errors_are_visible(monkeypatch):
    import subprocess

    markers = {Path("source.py"): "a" * 64}
    for code in (1, 128):
        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a, code, b""))
        if code == 1:
            assert path_audit.recorded_markers("revision", markers) == []
        else:
            with pytest.raises(subprocess.CalledProcessError):
                path_audit.recorded_markers("revision", markers)
