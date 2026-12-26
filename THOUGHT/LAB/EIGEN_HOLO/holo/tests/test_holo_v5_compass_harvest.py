"""Phase-32 Compass Harvest & Primon Interval Certification test suite (strict `-W error`, ZERO PyTorch, ZERO SciPy)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from EIGEN_HOLO.eigen_buddy.core.runtime_v5 import EigenBuddyRuntimeV5
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.compass_harvest_v5 import (
    DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED,
    DECISION_CERTIFY_LAW,
    DECISION_JOINT_CONSISTENT,
    DECISION_OPEN_SET_JOINT_INCONSISTENT,
    DECISION_REJECT_CONTRADICTION,
    REPAIR_REGRESSION_CONFLICT,
    REPAIR_SAFE,
    certify_law_two_sided_interval,
    check_joint_single_world_consistency,
    evaluate_halfplane_polytope_repair_guard,
    run_phase_slabs_chisel_and_mica_audit,
    run_primon_interval_and_overtone_audit,
    run_redial_joint_open_set_audit,
    run_retrace_and_exploration_tax_audit,
)


def test_phase32_pillar1_retrace_qemu_and_weft_breakeven(tmp_path: Path) -> None:
    """Pillar 1 (`retrace` 098 + `weft` 096): Bare-metal QEMU full-log catalytic retrace recovers
    frozen early steps with 0 probes, 0 labels, 0 backup bytes, and 0-bit transcript parity."""
    res = run_retrace_and_exploration_tax_audit(tmp_path / "p1")
    assert res["ok"] is True
    assert res["weft_exploration_tax"]["ok"] is True
    assert res["weft_exploration_tax"]["breakeven_horizon"] == 12.0
    if not res.get("qemu_skipped"):
        qr = res["qemu_retrace"]
        assert res["kernel_banned_simd_avx_insns"] == 0
        assert qr["exact_0bit_parity"] is True
        assert qr["early_steps_recovered"] >= 4
        assert qr["retraced_act_count"] == qr["n_steps"]
        assert qr["retraced_act_count"] > qr["pass1_act_count"] > qr["raw_act_count"]
        assert qr["retrace_state_err"] == 0
        assert qr["max_state_err"] == 0
        assert qr["tape_exact_restored"] is True
        assert qr["kill_skip_uncompute_rc"] == -12


def test_phase32_pillar2_redial_joint_open_set_python_and_qemu(tmp_path: Path) -> None:
    """Pillar 2 (`redial` 092): Catches adversarial transcripts where EVERY step is locally familiar
    (>= 2/3 worlds) yet NO single world is jointly consistent across all steps."""
    res = run_redial_joint_open_set_audit(tmp_path / "p2")
    assert res["ok"] is True
    pb = res["python_benchmark"]
    assert pb["adversarial_naive_majority_false_commits"] == pb["n_trials_each"]
    assert pb["adversarial_joint_gate_catches"] == pb["n_trials_each"]
    assert pb["genuine_false_alarms"] == 0
    if not res.get("qemu_skipped"):
        qr = res["qemu_redial_open_set"]
        assert qr["exact_0bit_parity"] is True
        assert qr["locally_familiar_steps"] == qr["n_steps"]
        assert qr["joint_consistent_mask"] == 0
        assert qr["redial_joint_empty"] == 1
        assert qr["retraced_act_count"] == 0
        assert qr["retrace_state_err"] == 0 and qr["max_state_err"] == 0
        assert qr["tape_exact_restored"] is True
        assert qr["kill_skip_uncompute_rc"] == -12


def test_phase32_pillar3_phase_slabs_chisel_and_mica_gauge() -> None:
    """Pillar 3 (`phase_slabs` + `chisel` + `mica`): Non-additive single-weight restoration conflict,
    100% polytope guard recall, chisel uphill shear escape, and EigenCore coupled gauge invariance."""
    res = run_phase_slabs_chisel_and_mica_audit()
    assert res["ok"] is True
    ps = res["phase_slabs_polytope_guard"]
    assert ps["single_restore_00_status"] == REPAIR_REGRESSION_CONFLICT
    assert ps["single_restore_00_fixed_rows"] == [0]
    assert ps["single_restore_00_regressed_rows"] == [1]
    assert ps["joint_restore_00_01_status"] == REPAIR_SAFE
    assert ps["batch_patch_prediction_exact"] == "16/16"
    assert ps["reversible_shear_roundtrip_exact"] is True

    ch = res["chisel_uphill_shear_escape"]
    assert ch["greedy_local_trap_energy"] == 2
    assert ch["uphill_step_delta_e"] > 0
    assert ch["post_escape_global_energy"] == 0
    assert ch["catalytic_uncompute_exact"] is True

    mc = res["mica_eigencore_coupled_gauge"]
    assert mc["single_handle_breaks"] == "64/64"
    assert mc["coupled_qk_max_abs_err"] < 1e-13
    assert mc["coupled_vo_max_abs_err"] < 1e-13
    assert mc["coupled_4handle_cross_layer_max_abs_err"] < 1e-13
    assert mc["uncoupled_cross_layer_breaks"] == "16/16"


def test_phase32_pillar4_primon_two_sided_interval_and_overtone() -> None:
    """Pillar 4 (`PRIMONSWARM-20261226042409` + `overtone` 088): Exact two-sided interval soundness
    catching y=3, t=4, e=2 plus dyadic power-1..8 collision broken by odd power 3 (12*h^3)."""
    res = run_primon_interval_and_overtone_audit()
    assert res["ok"] is True
    pi = res["primon_two_sided_interval"]
    assert pi["counterexample_y3_t4_e2_decision"] == DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED
    assert pi["fp64_valid_certified"] == "33/33"
    assert pi["fp64_alt_rejected"] == "167/167"
    assert pi["fp32_valid_false_certified"] == 0
    assert pi["fp32_valid_abstain_compatible_uncertified"] == "33/33"
    assert pi["fp32_valid_false_rejected"] == 0
    assert pi["fp32_alt_rejected"] == "167/167"
    assert pi["multi_wave_aliased_residual"] < 1e-14
    assert pi["multi_wave_offgrid_separation"] > 0.5

    ov = res["overtone_dyadic_vs_odd3"]
    assert ov["gaps_powers_1_2_4_8_16"][:3] == [0, 0, 0]
    assert ov["gaps_powers_1_2_4_8_16"][3] > 0
    assert ov["t4_gap_exceeds_3pct_of_d"] is True
    assert ov["odd_power_3_integer_identity_exact"] is True
    assert ov["odd_power_3_12h3_max_rel_err"] < 1e-10


def test_phase32_cli_runtime_facade_and_zero_torch_scipy(tmp_path: Path, capsys) -> None:
    """Verify `holo compass-harvest` CLI, EigenBuddyRuntimeV5 Phase-32 methods, and strict zero Torch/SciPy."""
    rt = EigenBuddyRuntimeV5(tmp_path / "rt_p32")
    assert rt.certify_law_two_sided(1.0, 4.0, 2.0)["decision"] == DECISION_CERTIFY_LAW
    assert rt.certify_law_two_sided(3.0, 4.0, 2.0)["decision"] == DECISION_ABSTAIN_COMPATIBLE_UNCERTIFIED
    assert rt.certify_law_two_sided(7.0, 4.0, 2.0)["decision"] == DECISION_REJECT_CONTRADICTION

    jc_bad = rt.check_joint_consistency([[False, True, True], [True, False, True], [True, True, False]])
    assert jc_bad["decision"] == DECISION_OPEN_SET_JOINT_INCONSISTENT
    jc_ok = rt.check_joint_consistency([[True, True, True], [True, False, True]])
    assert jc_ok["decision"] == DECISION_JOINT_CONSISTENT

    a_c = np.array([[1000, 1000], [1000, -1000]], dtype=np.int64)
    w_t = np.array([[0.00065, 0.00030]], dtype=np.float64)
    w_c = np.array([[0.00020, -0.00010]], dtype=np.float64)
    assert rt.evaluate_halfplane_repair_guard(a_c, w_t, w_c, [(0, 0)])["status"] == REPAIR_REGRESSION_CONFLICT
    assert rt.evaluate_halfplane_repair_guard(a_c, w_t, w_c, [(0, 0), (0, 1)])["status"] == REPAIR_SAFE

    rc = run_cli(["compass-harvest", "--tmp-dir", str(tmp_path / "cli_p32")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True

    # Strict subprocess isolation check so ZERO Torch/SciPy holds even when co-collected with PyTorch tests!
    lab_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; "
            "from EIGEN_HOLO.holo.container.compass_harvest_v5 import run_phase_slabs_chisel_and_mica_audit; "
            "from EIGEN_HOLO.eigen_buddy.core.runtime_v5 import EigenBuddyRuntimeV5; "
            "assert run_phase_slabs_chisel_and_mica_audit()['ok'] is True; "
            "assert 'torch' not in sys.modules and 'scipy' not in sys.modules; "
            "print('ZERO_TORCH_SCIPY_OK')",
        ],
        env={"PYTHONPATH": str(lab_root)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0 and "ZERO_TORCH_SCIPY_OK" in proc.stdout
