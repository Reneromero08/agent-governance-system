from types import SimpleNamespace

import pytest

from _lib.experiments import accounting, decode
from _tools.adapter_links import ACCOUNT, COMPASS, for_driver
from _tools.lab_inventory import LAB


def test_linux_lifetime_totals_and_larger_peak(monkeypatch):
    calls = []
    def read(who):
        calls.append(who)
        return SimpleNamespace(ru_utime=1.25, ru_stime=.000006,
                               ru_maxrss=1024 if len(calls) == 1 else 2049)
    monkeypatch.setattr(accounting.resource, "getrusage", read)
    monkeypatch.setattr(accounting.time, "monotonic", lambda: 41.1234567)
    assert accounting.usage(40.) == dict(wall=1.12346, cpu=2.50001, peak=2.001)
    assert calls == [accounting.resource.RUSAGE_SELF, accounting.resource.RUSAGE_CHILDREN]
    for start in (True, float("nan"), float("inf"), 42):
        with pytest.raises(ValueError):
            accounting.usage(start)
    monkeypatch.setattr(accounting.sys, "platform", "darwin")
    with pytest.raises(RuntimeError):
        accounting.usage(40)


@pytest.mark.parametrize("capture,check", [("score", "replay"), ("record", "check")])
def test_capture_once_and_fail_closed(tmp_path, capture, check):
    row = {"z": 1, "a": [False]}
    def run(value=row, **kwargs):
        return accounting.receipt(tmp_path, "cost.json", value, **kwargs)
    for mode in ("typo", True, "preflight", check):
        with pytest.raises(ValueError):
            run(mode=mode)
    with pytest.raises(ValueError):
        run()
    with pytest.raises(ValueError):
        run({"z": float("nan")}, mode=capture)
    assert not (tmp_path / "cost.json").exists()
    digest = run(mode=capture)
    assert run(mode=check) == run() == digest
    with pytest.raises(FileExistsError):
        run(mode=capture)
    with pytest.raises(ValueError):
        run({**row, "z": 1.0})
    assert (tmp_path / "cost.json").read_bytes() == b'{"a":[false],"z":1}\n'


@pytest.mark.parametrize("name,pin", [
    ("knowability_reports/rebid_gate.json", "c3a8f46fbd7a555be00fcfafbf3e0212ba0135f50028b44ab6cce9300df28d3f"),
    ("knowability_reports/backcast_gate.json", "fed32ac032d77cf38bbcecefa027adfec19d0cad5635f352f50e7f2baf12a363"),
    ("knowability_engine/common_record/grades.json", "287e4298f8f09fcdb5cb9773a34e0ac7bce8ace7f3d20ace8185cc4bd53ba2df"),
])
def test_recorded_json_preserves_bytes(name, pin):
    root = LAB / COMPASS
    assert accounting.receipt(root, name, decode((root / name).read_bytes())) == pin


def test_accounting_routes_to_both_helpers():
    tips = for_driver(COMPASS + "knowability_reports/backcast_run.py")
    assert {label.split()[0] for path, label in tips if path == ACCOUNT} == {"usage", "receipt"}
