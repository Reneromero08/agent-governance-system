from unittest.mock import Mock

import pytest

from _refactor import push_readiness as pr, install_push_readiness as installer

BASE, HEAD = "a" * 40, "b" * 40
LAB = pr.scope.PathClass.LAB_PAYLOAD


def test_background_is_local_and_checks_pins_before_start():
    unit = installer.units()["service"]
    assert f"WorkingDirectory={installer.ROOT}\n" in unit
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


def test_only_new_commits_rechecked_and_policy_change_invalidates(monkeypatch):
    check = Mock(return_value=LAB)
    monkeypatch.setattr(pr, "check_commit", check)
    with pr.closing(pr.sqlite3.connect(":memory:")) as db:
        assert pr.Verified(db, "v1")(BASE) == LAB
        again = pr.Verified(db, "v1")
        assert again(BASE) == again(HEAD) == LAB
        assert (again.checked, again.hits) == (1, 1)
        assert pr.Verified(db, "v2")(BASE) == LAB
        assert check.call_count == 3
        db.execute("UPDATE verified SET fingerprint='broken'")
        assert again(HEAD) == LAB
        assert check.call_count == 4


def test_errors_and_nonlab_routes_never_cached(monkeypatch):
    check = Mock(side_effect=[ValueError("bad"), pr.scope.PathClass.MAIN,
                              pr.scope.PathClass.LAB_BOUNDARY_CONTROL, None])
    monkeypatch.setattr(pr, "check_commit", check)
    with pr.closing(pr.sqlite3.connect(":memory:")) as db:
        run = pr.Verified(db, "v1")
        with pytest.raises(ValueError, match="bad"):
            run(HEAD)
        assert run(HEAD) == pr.scope.PathClass.MAIN
        assert run(HEAD) == pr.scope.PathClass.LAB_BOUNDARY_CONTROL
        assert run(HEAD) is None
        assert not db.execute("SELECT * FROM verified").fetchall()


def test_cache_still_checks_live_remote_and_index(monkeypatch):
    monkeypatch.setattr(pr, "validate_checkout", lambda: None)
    monkeypatch.setattr(pr, "endpoints", lambda: (BASE, HEAD))
    monkeypatch.setattr(pr, "snapshot_status", lambda *args: "snapshot")
    monkeypatch.setattr(pr, "check_commit", Mock(return_value=LAB))
    monkeypatch.setattr(pr.scope, "staged_paths", Mock(side_effect=[(), ("staged",)]))
    monkeypatch.setattr(pr, "git", Mock(side_effect=[b"0", HEAD.encode(), b"0", HEAD.encode(),
                                                  HEAD.encode() + b" refs/heads/main"]))
    with pr.closing(pr.sqlite3.connect(":memory:")) as db:
        run = pr.Verified(db, "v1")
        assert "index clear" in pr.report(run)
        assert "WAIT" in pr.report(run)
        assert run.hits == 1
        with pytest.raises(ValueError, match="differs"):
            pr.report(run, live=True)


def test_snapshot_stays_pinned_when_agent_stages_and_advances_main(monkeypatch):
    newer = "c" * 40
    monkeypatch.setattr(pr, "validate_checkout", lambda: None)
    monkeypatch.setattr(pr, "endpoints", Mock(side_effect=[(BASE, HEAD), (BASE, newer)]))
    monkeypatch.setattr(pr.scope, "staged_paths", lambda: ("busy",))
    monkeypatch.setattr(pr, "git", Mock(side_effect=[b"0", HEAD.encode(), b"local"]))
    validate = Mock()
    monkeypatch.setattr(pr.snapshot_push, "validate", validate)
    result = pr.report(lambda _: LAB, pin=BASE + ".." + HEAD)
    assert "Lab snapshot eligible" in result and "ordinary push only" in result
    assert validate.call_args.args[0] == BASE + ".." + HEAD
    assert validate.call_args.args[1][0].local_sha == HEAD


def test_snapshot_never_uses_cached_main_authorization(monkeypatch):
    monkeypatch.setattr(pr.snapshot_push, "validate", Mock())
    monkeypatch.setattr(pr, "git", lambda *a: b"local")
    monkeypatch.setattr(pr.pre_push_guard, "load_receipt", Mock(side_effect=[
        {"head": HEAD, "base_sha": BASE}, None, {"head": HEAD, "base_sha": HEAD}]))
    assert "matching receipt" in pr.snapshot_status(BASE, HEAD, True)
    assert "blocked" in pr.snapshot_status(BASE, HEAD, True)
    with pytest.raises(ValueError, match="blocked"):
        pr.snapshot_status(BASE, HEAD, True, strict=True)


def test_reject_stale_pin_before_inspecting(monkeypatch):
    monkeypatch.setattr(pr, "validate_checkout", lambda: None)
    monkeypatch.setattr(pr, "endpoints", lambda: (BASE, HEAD))
    with pytest.raises(ValueError, match="origin/main"):
        pr.report(None, pin="c" * 40 + ".." + HEAD)


def test_snapshot_policy_dependencies_pinned():
    assert pr.Path(pr.snapshot_push.__file__).resolve() in installer.INPUTS
    assert pr.Path(pr.pre_push_guard.__file__).resolve() in installer.INPUTS


def test_boundary_never_advertises_snapshot(monkeypatch):
    monkeypatch.setattr(pr, "git", Mock(side_effect=[b"0", HEAD.encode()]))
    with pytest.raises(ValueError, match="ordinary"):
        pr.inspect(BASE, HEAD, lambda _: pr.scope.PathClass.LAB_BOUNDARY_CONTROL, True, True)


def test_exact_snapshot_receipt_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.setattr(pr.snapshot_push, "validate", Mock())
    monkeypatch.setattr(pr, "git", lambda *a: b"local")
    monkeypatch.setattr(pr.snapshot_push, "ROOT", tmp_path)
    token = pr.snapshot_push.receipt_path(BASE + ".." + HEAD)
    token.parent.mkdir(parents=True)
    token.write_text("invalid receipt")
    load = Mock(return_value=None)
    monkeypatch.setattr(pr.pre_push_guard, "load_receipt", load)
    assert "blocked" in pr.snapshot_status(BASE, HEAD, True)
    load.assert_called_once_with(token)
    pr.snapshot_status(BASE, "d" * 40, True)
    assert load.call_args.args[0] == pr.ROOT / "LAW/CONTRACTS/_runs/ALLOW_PUSH.token"
