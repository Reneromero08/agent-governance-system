"""Regression tests for CatOS v4.42 FormalGen bridges (CW-08 & ABC-01) and C-Wall 2 negative controls."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

FORMALGEN_ROOT = Path(__file__).resolve().parents[1]
LAB_ROOT = FORMALGEN_ROOT.parent
FRONTIER_DIR = (
    LAB_ROOT
    / "CAT_CAS"
    / "active"
    / "birth_of_a_compass"
    / "neon_compass_aids"
    / "catos"
    / "v4"
    / "frontier"
)
if str(FORMALGEN_ROOT) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_ROOT))

import cli  # noqa: E402
from formalgen.lean_certifier import find_lean_binary  # noqa: E402
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import FormalGenPipeline  # noqa: E402
from formalgen.schema import DimensionVec, FieldSpec, ObjectSpec  # noqa: E402
from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces  # noqa: E402

LIVE_LEAN = pytest.mark.skipif(
    find_lean_binary() is None,
    reason="Pinned Lean 4 binary unavailable",
)

BRIDGE_FILES = (
    "cw08_oblivious_batched_b3_t4.mechanism.json",
    "abc01_coherent_t5_liouville_bridge.mechanism.json",
)


@LIVE_LEAN
def test_cw08_and_abc01_register_as_live_equation_witnesses():
    pipe = FormalGenPipeline()
    for name in BRIDGE_FILES:
        mech = mechanism_from_json(FRONTIER_DIR / name)
        rec = pipe.register_mechanism(mech, require_equations=True)
        assert rec.accepted, (name, rec.to_dict())
        lc = rec.lean_certification
        assert lc["scope"] == "equation_witness"
        assert lc["point_status"] == "lean_kernel_verified"
        assert lc["opaque_laws"] == []
        assert lc["unresolved_conditions"] == []


@LIVE_LEAN
def test_cw08_and_abc01_digest_binding_rejects_mutation():
    pipe = FormalGenPipeline()
    for name, expected_law in (
        (BRIDGE_FILES[0], "verify_oblivious_batched_b3_and_deg4_ceiling"),
        (BRIDGE_FILES[1], "bridge_abc_rh_437_to_catalytic_bounds"),
    ):
        mech = mechanism_from_json(FRONTIER_DIR / name)
        mutated = replace(mech, title="Tampered Title")
        rec = pipe.register_mechanism(mutated, require_equations=True)
        assert not rec.accepted
        assert rec.lean_certification["opaque_laws"] == [expected_law]


@LIVE_LEAN
def test_abc_bridge_lean_predicates_reject_falsified_claims(tmp_path):
    lean_bin = find_lean_binary()
    assert lean_bin is not None
    base = (FORMALGEN_ROOT / "formalgen" / "AbcBridgePoints.lean").read_text(encoding="utf-8")
    falsified = (
        ("bad_cw08_deg4", "cw08BatchedB3 1 3 0 1 4 6 3 1 3 12 33 4096 16"),
        ("bad_cw08_calls", "cw08BatchedB3 1 3 0 1 3 6 3 0 4 12 33 4096 16"),
        ("bad_abc01_cwall2", "abc01CoherentLiouville 1 1 5 3 4 5 1 8 3 2 2 20 10 2 12"),
        ("bad_abc01_eq6", "abc01CoherentLiouville 1 1 5 1 4 5 0 8 3 2 2 20 10 2 12"),
    )
    for label, prop in falsified:
        src = (
            base
            + "\nnamespace FormalGen.Point\n"
            + f"theorem {label} : {prop} := by\n"
            + f"  unfold {prop.split()[0]}\n"
            + "  decide +kernel\n"
            + "end FormalGen.Point\n"
        )
        probe = tmp_path / f"{label}.lean"
        probe.write_text(src, encoding="utf-8")
        proc = subprocess.run([str(lean_bin), str(probe)], capture_output=True, text=True, timeout=60)
        assert proc.returncode != 0, f"Falsified claim {label} unexpectedly passed Lean"


def test_abc01_negative_control_prunes_fake_cwall2_crossing_claim():
    abc01 = mechanism_from_json(FRONTIER_DIR / BRIDGE_FILES[1])
    donor = abc01.object_map()[abc01.exit_object]
    fake_cwall2_claim = ObjectSpec(
        object_id="fake_cwall2_crossing_claim",
        fields=(
            FieldSpec(
                name="unbounded_reread_cwall2_crossed",
                label="unbounded_reread_cwall2_crossed",
                dim=DimensionVec(domain_unit="dimensionless"),
                math_type="boolean",
                lower=1.0,
                upper=1.0,
                required=True,
            ),
        ),
        witness=(("unbounded_reread_cwall2_crossed", 1.0),),
        description="Negative control: downstream claim demanding abc_rh_437 crosses C-Wall 2.",
    )
    match = match_object_interfaces(donor, fake_cwall2_claim)
    assert match.all_required_filled
    feas = check_joint_feasibility(donor, fake_cwall2_claim, match.matched_bindings)
    assert not feas.feasible, "Fake C-Wall 2 crossing claim must be pruned as joint-infeasible"


@LIVE_LEAN
def test_cw08_and_abc01_six_hop_chains_certify_end_to_end():
    mechs, _, failures = cli._collect_mechanisms()
    assert not failures
    by_id = {m.mechanism_id: m for m in mechs}
    chains = (
        (
            "blind_fold",
            "blind_resolve",
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw04_adaptive_catalytic_separations",
            "cat_cas_cw06_universal_t3_f2_sharpness",
            "cat_cas_cw08_oblivious_batched_b3_t4",
        ),
        (
            "blind_fold",
            "instrument_relay",
            "cat_cas_cw01_nonlinear_s5_palindrome_relay",
            "cat_cas_cw02_dihedral_commutator_audit",
            "cat_cas_cw03_wall2_quotient_killcheck",
            "cat_cas_abc01_coherent_t5_liouville_bridge",
        ),
    )
    pipe = FormalGenPipeline()
    for mid in sorted({m for chain in chains for m in chain}):
        rec = pipe.register_mechanism(by_id[mid], require_equations=True)
        assert rec.accepted, (mid, rec.to_dict())

    r_cw08 = pipe.certify_chain(chains[0], require_equations=True)
    assert r_cw08["certified"] and r_cw08["equation_witness_verified"] and not r_cw08["receipt_errors"]
    assert r_cw08["computed_output"]["batched_b3_total_calls"] == "4"
    assert r_cw08["computed_output"]["four_corner_deg4_solutions"] == "0"
    assert r_cw08["computed_output"]["b3_call_speedup_vs_seq"] == "3"

    r_abc01 = pipe.certify_chain(chains[1], require_equations=True)
    assert r_abc01["certified"] and r_abc01["equation_witness_verified"] and not r_abc01["receipt_errors"]
    assert r_abc01["computed_output"]["abc_live_modules_verified"] == "5"
    assert r_abc01["computed_output"]["coherent_t5_logk_lower_bound"] == "4"
    assert r_abc01["computed_output"]["liouville_multileg_improvement"] == "5"
    assert r_abc01["computed_output"]["unbounded_reread_cwall2_crossed"] == "0"
