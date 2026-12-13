"""Reproduce the two archived controls without invoking either hardware probe."""
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from formalgen import assemble_domain_chain_proof, audit_evidence_file, certify_point, find_lean_binary
from formalgen.cache_points import checked_payload
from formalgen.diagnostics import entropy_stage_ledger
from formalgen.loader import mechanism_from_json

HERE = ROOT.parent / "CAT_CAS/active/entropy_hardening"
RECORDS = list(map(mechanism_from_json, sorted(HERE.glob("eh09*mechanism.json"))))
LIVE = pytest.mark.skipif(not find_lean_binary(), reason="live Lean required")


def evidence(key):
    path = HERE / f"evidence_{key}.json"
    assert not audit_evidence_file(path)
    return json.loads(path.read_bytes())


def test_recompute_cache_fits_and_all_working_set_keys():
    ryzen, phenom = evidence("eh09"), evidence("eh09b_phenom")
    assert phenom["formalgen_certification"]["upstream_receipt_hash"] == ryzen["receipt"]["receipt_hash"]
    for i, rows in enumerate((ryzen["catalytic_sweep_rows"], phenom["phenom_sweep_rows"])):
        key = "working_set_bytes" if i else "n_bytes"
        for row in rows:
            size = row[key]
            inp = {"working_set_bytes": size}
            if not i:
                inp["logical_bits_erased"] = 0
            proof = assemble_domain_chain_proof([RECORDS[i]], initial_state=inp)
            final = proof.exact_states[-1]
            assert proof.scope == "equation_witness" and final["restore_fails"] == "0"
            if i:
                assert size == row["tape_bytes"] * 2
                assert Fraction(final["thickness_nn"]) == Fraction(str(row["phase58_geometry"]["boundary_thickness_nn_mean"]))
            else:
                assert Fraction(final["median_cycles"]) == Fraction(str(row["median_cyc"]))
                assert int(final["working_set_verified_bytes"]) == size
        x = np.array([r[key] for r in rows], dtype=float)
        ones = np.ones_like(x)
        if i:
            y = np.array([r["phase58_geometry"]["boundary_thickness_nn_mean"] for r in rows])
            a = [ones, *(x > n for n in (65536, 524288, 6291456))]
        else:
            y = np.array([r["median_cyc"] for r in rows])
            a = [ones, x/64, *(np.maximum(0, x-n)/64 for n in (32768, 524288, 33554432))]
        design = np.column_stack(a)
        fit = design @ np.linalg.lstsq(design, y, rcond=None)[0]
        r2 = 1 - np.sum((fit-y)**2) / np.sum((y-y.mean())**2)
        assert round(r2, 6) == (0.896007 if i else 0.999998)


def test_reject_drift_and_leave_unsampled_sizes_opaque():
    data = evidence("eh09")
    data["catalytic_sweep_rows"][4]["median_cyc"] = 500
    with pytest.raises(ValueError, match="measurements differ"):
        checked_payload("evidence_eh09.json", data)
    proof = assemble_domain_chain_proof([RECORDS[1]], initial_state={"working_set_bytes": 4097})
    assert proof.scope == "interface_witness"


def test_entire_handoff_is_current_and_bound_to_eh15():
    ten = evidence("eh10")
    ledger = ten["verified_stage1_to_4_receipt_ledger"]
    assert ledger == entropy_stage_ledger(HERE)
    assert len(ledger) == 10 and all(len(v["receipt_hash"]) == 64 for v in ledger.values())
    assert ledger["GROK-FG"]["receipt_hash"] == evidence("grok_screen")["receipt"]["receipt_hash"]
    assert evidence("eh15")["formalgen_certification"]["upstream_receipt_hash"] == ten["receipt"]["receipt_hash"]

    def corrupt(p):
        data = json.loads(p.read_bytes())
        if p.name == "evidence_grok_screen.json":
            data["verdict"] = "different"
        return json.dumps(data)

    errors = audit_evidence_file(HERE / "evidence_eh10.json", read=corrupt)
    assert "GROK-FG" in str(errors)


@LIVE
def test_kernel_uses_observed_latency_and_half_size_tape():
    proof = assemble_domain_chain_proof(RECORDS)
    assert proof.exact_states[1]["median_cycles"] == "3441/16"
    assert proof.exact_states[-1]["thickness_nn"] == "901633/1000000"
    assert certify_point(proof.point_lean).status == "lean_kernel_verified"
    for old, new in [("3441 / 16", "500 / 1"), ("901633 / 1000000", "1 / 1"),
                     ("499999 / 500000", "1 / 1")]:
        assert old in proof.point_lean
        assert not certify_point(proof.point_lean.replace(old, new)).passed
