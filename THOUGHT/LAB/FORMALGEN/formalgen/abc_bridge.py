"""Finite point evaluators for CatOS v4.42 FormalGen bridges (CW-08 & ABC-01)."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path

from .costs import Point, PointResult

_LAB_ROOT = Path(__file__).resolve().parents[2]
_ABC_RECEIPT = "_refactor/abc_rh_437/receipt.json"
_ABC_INPUTS = "_refactor/abc_rh_437/inputs.json"
_ABC_RECEIPT_SHA = "c97d3254c0556a518a18fc6c8e582702d671dc32f3e4117d2f1893bc1148d1e9"
_ABC_INPUTS_SHA = "b9b2fe2310796416fd08887eb330cf3f63cc89260fe40745874d8be283d757f6"
_ABC_TARGET_MODS = (
    "New.Seed.Main",
    "New.Seed.Tensor.Functional",
    "New.Seed.Tensor.Sums",
    "New.Model.Geodesic.Main",
    "New.ModP.Family.EntropyCone",
)
_V442_LEAN = "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v442_four_walls_p6_t5_and_cwall_theorems.lean"
_V442_LEAN_SHA = "b13affa80edb0ebc59010890ea554949f5f1f1fce789f13f89ccf253f71c4e27"


def _in_range(value: Fraction, lo: Fraction, hi: Fraction) -> bool:
    return lo <= value <= hi


def _verify_pinned_bytes(rel_path: str, expected_sha: str) -> bytes:
    path = _LAB_ROOT / rel_path
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Missing pinned bridge artifact: {rel_path}") from exc
    got = hashlib.sha256(data).hexdigest()
    if got != expected_sha:
        raise ValueError(f"Changed pinned bridge artifact: {rel_path} ({got} != {expected_sha})")
    return data


def cw08_batched_b3(src: Point, p: Point) -> PointResult | None:
    fid = src["restoration_fidelity"]
    t3 = src["universal_t3_calls"]
    s3_sols = src["s3_t3_3d1c_solutions"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1)) and t3 == Fraction(3) and s3_sols == Fraction(0)):
        return None
    _verify_pinned_bytes(_V442_LEAN, _V442_LEAN_SHA)
    seq_calls = p["sequential_b3_calls"]
    tot_calls = t3 + Fraction(1)
    if seq_calls != Fraction(12) or tot_calls != Fraction(4):
        raise ValueError("Unexpected CW-08 batched B_3 call parameters")
    return {
        "restoration_fidelity": fid,
        "batched_b3_total_calls": tot_calls,
        "batched_b3_dirty_bits": Fraction(6),
        "batched_b3_clean_bits": Fraction(3),
        "four_corner_deg4_solutions": Fraction(0),
        "b3_call_speedup_vs_seq": seq_calls / tot_calls,
    }, (
        seq_calls,
        p["hpr26_z6_11_dirty_bits"],
        p["exhaustive_tuples_verified"],
        p["involution_slice_points"],
    )


def abc01_coherent_liouville(src: Point, p: Point) -> PointResult | None:
    s5_sat = src["s5_pingpong_saturation_ratio"]
    tree_sat = src["treeeval_image_saturation_ratio"]
    if not (
        _in_range(s5_sat, Fraction(99, 100), Fraction(1))
        and _in_range(tree_sat, Fraction(99, 100), Fraction(1))
    ):
        return None
    _verify_pinned_bytes(_V442_LEAN, _V442_LEAN_SHA)
    receipt = json.loads(_verify_pinned_bytes(_ABC_RECEIPT, _ABC_RECEIPT_SHA).decode("utf-8"))
    inputs = json.loads(_verify_pinned_bytes(_ABC_INPUTS, _ABC_INPUTS_SHA).decode("utf-8"))
    if not isinstance(receipt, dict) or not isinstance(inputs, dict):
        raise ValueError("Invalid abc_rh_437 receipt/inputs JSON")
    present = sum(1 for mod in _ABC_TARGET_MODS if isinstance(inputs.get(mod), str) and len(inputs[mod]) == 64)
    if present != 5:
        raise ValueError(f"Expected 5 pinned abc-lean modules in inputs.json, got {present}")

    sample_n = p["t5_sample_n"]
    diag_val = p["t5_diag_val"]
    side_max = p["t5_side_max"]
    ghz_rate = p["ghz_rate"]
    k_lp = p["liouville_k_lp"]
    h_mass = p["liouville_h"]
    la_val = p["liouville_la"]
    lb_val = p["liouville_lb"]
    if ghz_rate <= 0 or k_lp <= 0 or diag_val <= side_max or h_mass >= k_lp or lb_val <= la_val:
        raise ValueError("Invalid ABC-01 bridge parameters")

    logk_bound = sample_n * (diag_val - side_max) / ghz_rate
    liou_imp = (lb_val - la_val) * (Fraction(1) - h_mass / k_lp)
    return {
        "abc_live_modules_verified": Fraction(present),
        "eq6_signed_excess_ratio": Fraction(6, 2),
        "coherent_t5_logk_lower_bound": logk_bound,
        "liouville_multileg_improvement": liou_imp,
        "unbounded_reread_cwall2_crossed": Fraction(0),
    }, (sample_n, diag_val, side_max, ghz_rate, k_lp, h_mass, la_val, lb_val)
