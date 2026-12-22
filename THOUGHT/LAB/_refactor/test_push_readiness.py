from unittest.mock import Mock

import pytest

from _refactor import push_readiness as pr, install_push_readiness as installer

BASE, HEAD = "a" * 40, "b" * 40
LAB = pr.scope.PathClass.LAB_PAYLOAD


def test_background_is_local_and_checks_pins_before_start():
    unit = installer.units()["service"]
    assert "RestrictAddressFamilies=AF_UNIX" in unit
    assert "sha256sum --check" in unit and "--live" not in unit
    assert pr.Path(pr.__file__).resolve() in installer.INPUTS
    assert pr.Path(pr.scope.__file__).resolve() in installer.INPUTS
    assert pr.Path(pr.lab_checks.__file__).resolve() in installer.INPUTS


def test_staging_and_ref_changes_are_live(monkeypatch):
    monkeypatch.setattr(pr, "validate_checkout", lambda: None)
    monkeypatch.setattr(pr, "endpoints", Mock(side_effect=[(BASE, HEAD)] * 3 + [(BASE, BASE)]))
    monkeypatch.setattr(pr, "inspect", lambda *a: "passed")
    monkeypatch.setattr(pr.scope, "staged_paths", lambda: ("pending",))
    assert "WAIT" in pr.report(None)
    with pytest.raises(ValueError, match="Refs changed"):
        pr.report(None)


@pytest.mark.parametrize("last,expected", [(LAB, "Lab preflight"), (pr.scope.PathClass.MAIN, "MAIN gate"),
                                           (pr.scope.PathClass.LAB_BOUNDARY_CONTROL, "BOUNDARY")])
def test_strictest_route(monkeypatch, last, expected):
    monkeypatch.setattr(pr, "git", Mock(side_effect=[b"0", (BASE+"\n"+HEAD).encode()]))
    assert expected in pr.inspect(BASE, HEAD, Mock(side_effect=[LAB, last]))


def test_divergence_and_scope_violation_stop(monkeypatch):
    monkeypatch.setattr(pr, "git", Mock(side_effect=[b"1", b"0", HEAD.encode()]))
    with pytest.raises(ValueError, match="diverged"):
        pr.inspect(BASE, HEAD, None)
    with pytest.raises(ValueError, match=HEAD):
        pr.inspect(BASE, HEAD, Mock(side_effect=pr.scope.ScopeViolation("mixed")))


def test_rename_crossing_boundary_rejected(monkeypatch):
    monkeypatch.setattr(pr.scope, "commit_paths", lambda _: ("old.py", "THOUGHT/LAB/new.py"))
    with pytest.raises(pr.scope.ScopeViolation):
        pr.check_commit(HEAD)


@pytest.mark.parametrize("row", [b"", b"wrong blob 123", HEAD.encode()+b" blob 104857601"])
def test_bad_or_oversized_blob(monkeypatch, row):
    raw = f":000000 100644 {BASE} {HEAD} A\0name\0".encode()
    monkeypatch.setattr(pr, "git", Mock(side_effect=[raw, row]))
    with pytest.raises(ValueError):
        pr.check_blobs(HEAD)
