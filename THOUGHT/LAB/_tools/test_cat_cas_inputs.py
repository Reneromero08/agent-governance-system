from hashlib import sha256
import sys

import pytest

from _lib.runtime.cat_cas import paths, resolve_input
from _tools import lab


def test_legacy_and_prefixed_inputs_resolve_without_search_path_edits(capsys):
    before = list(sys.path)
    old = "7_decoder/50_phase_bm_cpu/50_5_8_boundary_scaling/README.md"
    target = "CAT_CAS/dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/README.md"
    assert lab.main(["cat-input", old]) == 0
    assert capsys.readouterr().out.strip() == target
    for name in (target, "THOUGHT/LAB/CAT_CAS/" + old.replace("/", "\\"), old):
        assert resolve_input(name) == lab.lab_root() / target
    assert sys.path == before


def test_pin_and_missing_input():
    local = "control/path_aliases.json"
    pin = sha256((paths.cat_cas_root() / local).read_bytes()).hexdigest()
    assert resolve_input(local, expected=pin).is_file()
    with pytest.raises(ValueError):
        resolve_input(local, expected="0" * 64)
    with pytest.raises(ValueError):
        resolve_input("control/absent_read_only.json")


@pytest.mark.parametrize("name", ("../abc", "CAT_CAS/../control", r"C:\drive", r"..\x", "/etc", ""))
def test_reject_escapes(name):
    with pytest.raises(ValueError):
        resolve_input(name)


def test_alias_must_stay_inside_cat_cas(monkeypatch):
    monkeypatch.setattr(paths, "resolve_path", lambda *a, **kw: lab.lab_root() / "_tools/lab.py")
    with pytest.raises(ValueError):
        resolve_input("old.py")
