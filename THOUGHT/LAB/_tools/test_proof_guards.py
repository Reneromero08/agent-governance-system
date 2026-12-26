import subprocess
import sys

import pytest

from _tools import proof_guards as g


def test_all_original_mutations_and_compiler_reports():
    results = g.verify()
    assert len(results) == 14
    assert sum(len(r["names"]) for r in results) == 72
    assert sum(len(r["rejected"]) for r in results) == 57
    assert len({n for r in results for n in r["names"]}) == 66


def test_optimized_interpreter_stops_before_loading_inputs():
    run = subprocess.run([sys.executable, "-E", "-s", "-O", "-B", "-m", "_tools.proof_guards"],
                         cwd=g.lab_root(), capture_output=True, text=True)
    assert run.returncode != 0 and "Verification requires assertions" in run.stderr


def test_compound_source_and_registry_drift():
    m = g.manifest()
    files = g.inputs(g.COMPASS, m["pins"])
    case, = [c for c in m["proofs"] if c["driver"].endswith("proof73.py")]
    with pytest.raises(ValueError, match="proof bytes"):
        g.replay(case, {**files, g.PARENT: files[g.PARENT] + b" "})
    name = str(g.COMPASS.relative_to(g.lab_root()) / case["driver"])
    pins = {g.INDEX: g.PIN, name: m["pins"][case["driver"]]}
    assert g.covered(name, pins)
    assert not g.covered(name, {**pins, name: "0"*64})
    assert not g.covered(name, {**pins, g.INDEX: "0"*64})
