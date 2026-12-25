"""Tests for bounded parallel Lean certification, ContextVar propagation, and graph chain cap."""
from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path
import sys
import time

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = FORMALGEN_ROOT.parent
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

import cli  # noqa: E402
from formalgen.lean_certifier import (  # noqa: E402
    default_lean_workers,
    find_lean_binary,
    historical_compass_replay,
    map_parallel,
    pinned_lean_version,
)
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import FormalGenPipeline, precertify_mechanisms  # noqa: E402

LIVE_LEAN = pytest.mark.skipif(
    find_lean_binary() is None,
    reason="Lean 4 binary unavailable",
)


def test_default_lean_workers_validation(monkeypatch):
    monkeypatch.delenv("FORMALGEN_WORKERS", raising=False)
    n = default_lean_workers()
    assert 1 <= n <= 12
    assert default_lean_workers(1) == 1
    assert default_lean_workers(4) == 4

    monkeypatch.setenv("FORMALGEN_WORKERS", "3")
    assert default_lean_workers() == 3
    assert default_lean_workers(2) == 2

    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            default_lean_workers(bad)

    for bad_env in ("0", "-2", "abc"):
        monkeypatch.setenv("FORMALGEN_WORKERS", bad_env)
        with pytest.raises(ValueError):
            default_lean_workers()


def test_map_parallel_preserves_order_and_contextvars():
    var: ContextVar[str] = ContextVar("test_parallel_var", default="unset")
    token = var.set("bound_value")
    try:
        def work(idx: int) -> tuple[int, str, str | None]:
            time.sleep(0.03 * (4 - idx))
            return idx, var.get(), pinned_lean_version()

        with historical_compass_replay():
            out = map_parallel(work, [0, 1, 2, 3], workers=4)
        assert [row[0] for row in out] == [0, 1, 2, 3]
        assert all(row[1] == "bound_value" for row in out)
        assert all(row[2] == "4.35.0" for row in out)
    finally:
        var.reset(token)


def test_graph_max_chains_default_and_override():
    assert cli.GRAPH_MAX_CHAINS == 2000
    parser = cli.build_parser()
    args = parser.parse_args(["graph"])
    assert args.max_chains is None
    assert args.workers is None

    args_custom = parser.parse_args(["graph", "--max-chains", "150", "--workers", "4"])
    assert args_custom.max_chains == 150
    assert args_custom.workers == 4

    code, payload = cli.run_graph(max_chains=2)
    assert code == 0
    assert payload["truncated"] is True
    assert payload["screened_chain_count"] == 2

    with pytest.raises(ValueError, match="max_chains"):
        cli.run_graph(max_chains=0)


@LIVE_LEAN
def test_parallel_check_matches_serial_bit_for_bit():
    cw_dir = LAB_ROOT / "CAT_CAS" / "active" / "compass_wall_bridge"
    paths = [
        str(cw_dir / "cw01_nonlinear_s5_palindrome_relay.mechanism.json"),
        str(cw_dir / "cw02_dihedral_commutator_audit.mechanism.json"),
        str(cw_dir / "cw04_adaptive_catalytic_separations.mechanism.json"),
    ]
    c1, p1 = cli.run_check(paths, False, True, require_equations=True, workers=1)
    c4, p4 = cli.run_check(paths, False, True, require_equations=True, workers=4)
    assert c1 == 0 and c4 == 0
    assert p1 == p4


@LIVE_LEAN
def test_parallel_chain_certification_matches_serial_bit_for_bit():
    cw_dir = LAB_ROOT / "CAT_CAS" / "active" / "compass_wall_bridge"
    mechs = [
        mechanism_from_json(cw_dir / name)
        for name in (
            "cw01_nonlinear_s5_palindrome_relay.mechanism.json",
            "cw02_dihedral_commutator_audit.mechanism.json",
            "cw03_wall2_quotient_killcheck.mechanism.json",
            "cw04_adaptive_catalytic_separations.mechanism.json",
            "cw06_universal_t3_f2_sharpness.mechanism.json",
        )
    ]
    pre = precertify_mechanisms(mechs, workers=4)
    p_serial = FormalGenPipeline()
    p_parallel = FormalGenPipeline()
    for m in mechs:
        p_serial.register_mechanism(m, require_equations=True, _precertified=pre)
        p_parallel.register_mechanism(m, require_equations=True, _precertified=pre)

    chain_paths = [
        ("cat_cas_cw01_nonlinear_s5_palindrome_relay", "cat_cas_cw02_dihedral_commutator_audit"),
        ("cat_cas_cw01_nonlinear_s5_palindrome_relay", "cat_cas_cw04_adaptive_catalytic_separations"),
        (
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw02_dihedral_commutator_audit",
            "cat_cas_cw03_wall2_quotient_killcheck",
        ),
        (
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw04_adaptive_catalytic_separations",
            "cat_cas_cw06_universal_t3_f2_sharpness",
        ),
    ]
    r_serial = [p_serial.certify_chain(path, require_equations=True) for path in chain_paths]
    r_parallel = p_parallel.certify_chains_parallel(chain_paths, require_equations=True, workers=4)
    assert r_parallel == r_serial
    assert p_parallel._last_receipt_hash == p_serial._last_receipt_hash
    assert p_parallel._chain_results == p_serial._chain_results
