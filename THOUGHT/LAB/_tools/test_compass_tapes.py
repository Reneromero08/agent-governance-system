import pytest

from _lib.experiments import decode, inputs
from _lib.runtime import guest
from _tools import compass_tapes as cli


def test_all_tapes_without_running_drivers_and_graph_pin_drift(monkeypatch):
    monkeypatch.setattr(guest.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected child"))
    assert cli.verify() == 29
    files = {**cli.registry(), cli.INDEX: cli.PIN}
    edges = list(cli.links(files))
    assert len(edges) == 10 and all(e["kind"].endswith("pinned") for e in edges)
    files[edges[-1]["target"]] = "x"
    assert list(cli.links(files))[-1]["kind"].endswith("drift")


def test_missing_duplicate_mismatched_or_wrong_generator():
    n, src, dst = list(cli.pairs())[-1]
    raw = inputs(cli.lab_root(), cli.registry())
    data = decode(raw[dst])
    with pytest.raises(ValueError):
        cli.check(n, "pass", data)
    with pytest.raises(ValueError):
        cli.check(n, "_wrap_packet(1, 2)\n_wrap_packet(1, 3)", data)
    first = next(v for k, v in data.items() if k.startswith("boot1_"))
    for obj, key, wrong in [(first["boot"], "tape_restored", 1),
                            (first["boot"], "tape_sha256", "a"*64),
                            (first["meta"], "tape_seed", 0)]:
        old = obj[key]
        obj[key] = wrong
        with pytest.raises(ValueError):
            cli.check(n, raw[src], data)
        obj[key] = old
    for value in (True, -1, 2**32, 1.0):
        with pytest.raises(ValueError):
            guest.expected_tape_sha(value)


def test_scratch_never_falls_back_to_repository_or_memory(monkeypatch, tmp_path):
    monkeypatch.delenv("AGS_LAB_SCRATCH", raising=False)
    with pytest.raises(ValueError):
        guest.scratch_parent()
    monkeypatch.setenv("AGS_LAB_SCRATCH", str(cli.lab_root()))
    with pytest.raises(ValueError):
        guest.scratch_parent()
    monkeypatch.setenv("AGS_LAB_SCRATCH", str(tmp_path))
    monkeypatch.setattr(guest.subprocess, "check_output", lambda *a, **k: "tmpfs 0:1")
    with pytest.raises(ValueError):
        guest.scratch_parent()
