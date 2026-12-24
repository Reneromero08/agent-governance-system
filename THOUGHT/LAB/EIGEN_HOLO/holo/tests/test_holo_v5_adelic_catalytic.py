"""Adversarial Phase-9 test suite: Primon/GRH Character-Orthogonal Holography & Two-Place Adelic Catalysis."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container import (
    HoloDriveV5,
    adelic_two_place_catalytic_op,
    analyze_adelic_dual_metric,
    analyze_cat0_tripod_curvature,
    analyze_liouville_tensor_bound,
    dirichlet_character_matrix,
    grh_prime_clock_params,
    illuminate_character_adapter,
    primon_mobius_cube_extract,
    put_character_adapter_bank,
    run_two_place_catalytic_killchecks,
)
from EIGEN_HOLO.holo.container.cli import run_cli


def test_grh_characters_and_primon_mobius_cube_isolation() -> None:
    grh = grh_prime_clock_params(min_channels=8, require_ntt_size=64)
    assert grh["prime_p"] == 257
    assert grh["within_grh_bach_bound"] is True

    grh_s = grh_prime_clock_params(min_channels=8)
    assert grh_s["prime_p"] == 11  # phi = 10 >= 8
    U = dirichlet_character_matrix(grh_s["prime_p"])
    assert U.shape == (10, 10)
    gram = U @ np.conj(U.T)
    assert float(np.max(np.abs(gram - np.eye(10)))) < 1e-12

    # Primon blind_period/LAW.md Mobius hypercube test:
    # Signal has global conductor 41^(1/2 - s) + missing primes {2, 3, 5}
    def ratio_fn(s: complex, primes: list[int]) -> complex:
        v = (41.0 ** (0.5 - s)) * complex(-0.6, 0.8)
        for q in primes:
            x = q ** (-s)
            v *= (1.0 - 0.4 * x + 0.1 * x * x) / (1.0 - 0.4 * (q ** (-1.0)) / x + 0.1 * ((q ** (-1.0)) / x) ** 2)
        return v

    # Target prime 5 IS present -> face != 1, full cube == 1 (all in menu)
    hit = primon_mobius_cube_extract(
        lambda s: ratio_fn(s, [2, 3, 5]), s0=complex(0.65, 1.7), trial_primes=[2, 3, 5, 7], target_prime=5
    )
    assert hit["face_vertices"] == 8
    assert hit["face_dist_from_one"] > 1e-3
    assert hit["full_cube_dist_from_one"] < 1e-11

    # Target prime 7 is ABSENT -> face == 1 to machine precision!
    absent = primon_mobius_cube_extract(
        lambda s: ratio_fn(s, [2, 3, 5]), s0=complex(0.65, 1.7), trial_primes=[2, 3, 5, 7], target_prime=7
    )
    assert absent["face_dist_from_one"] < 1e-11

    # Outsider prime 13 breaks full cube!
    outsider = primon_mobius_cube_extract(
        lambda s: ratio_fn(s, [2, 3, 13]), s0=complex(0.65, 1.7), trial_primes=[2, 3, 5, 7], target_prime=5
    )
    assert outsider["full_cube_dist_from_one"] > 1e-4


def test_zero_crosstalk_grh_character_adapter_bank_and_shannon_wall(tmp_path: Path) -> None:
    rng = np.random.default_rng(909)

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    # 1. Structured/bandlimited 8 skills (64x64 = 4096 elems, each skill occupies <= 300 Fourier modes
    #    within slots_per_skill = 4096 // 10 = 409 -> ZERO crosstalk, cos = 1.000000!)
    n_skills = 8
    flat_n = 64 * 64
    rfft_len = flat_n // 2 + 1
    skills_band: dict[str, np.ndarray] = {}
    for k in range(n_skills):
        spec = np.zeros(rfft_len, dtype=np.complex64)
        # Distinct frequency bands / sparse spectral atoms (200 modes per skill <= 409 slot budget)
        idx = rng.choice(rfft_len, size=200, replace=False)
        spec[idx] = (rng.standard_normal(200) + 1j * rng.standard_normal(200)).astype(np.complex64)
        spec[0] = np.real(spec[0])
        spec[-1] = np.real(spec[-1])
        skills_band[f"skill_{k}"] = np.fft.irfft(spec, n=flat_n, norm="ortho").reshape(64, 64).astype(np.float32)

    p = tmp_path / "char_bank.holo"
    drv = HoloDriveV5.create(p, note="GRH character adapter bank")
    try:
        meta = put_character_adapter_bank(drv, "grh_8", skills_band)
        drv.commit(note="commit GRH character bank")
        assert meta["grh"]["prime_p"] == 11
        assert meta["mean_energy_retained"] > 0.99999

        # Every single skill decodes with ZERO crosstalk (cos > 0.999999 vs 0.456 random HRR!)
        for k in range(n_skills):
            rec, info = illuminate_character_adapter(drv, "grh_8", {f"skill_{k}": 1.0})
            assert info["zero_crosstalk_full_aperture"] is True
            assert _cos(rec, skills_band[f"skill_{k}"]) > 0.999999
            assert float(np.max(np.abs(rec - skills_band[f"skill_{k}"]))) < 1e-4

        # Continuous multi-skill blend (0.7*skill_0 + 0.3*skill_5): EXACT cos = 1.000000!
        tgt_blend = 0.7 * skills_band["skill_0"] + 0.3 * skills_band["skill_5"]
        rec_b, _ = illuminate_character_adapter(drv, "grh_8", {"skill_0": 0.7, "skill_5": 0.3})
        assert _cos(rec_b, tgt_blend) > 0.999999

        # 50% physical plate cut survival via global unitary diffuser!
        rec_half, info_h = illuminate_character_adapter(
            drv, "grh_8", {"skill_0": 0.7, "skill_5": 0.3}, aperture_fraction=0.5
        )
        assert info_h["aperture_fraction"] == 0.5
        assert _cos(rec_half, tgt_blend) > 0.65

        # 2. Honest Shannon capacity-wall control: 8 dense white-noise matrices MUST report truncation!
        skills_noise = {f"n_{k}": rng.standard_normal((32, 32)).astype(np.float32) for k in range(8)}
        meta_noise = put_character_adapter_bank(drv, "noise_wall", skills_noise)
        drv.commit(note="commit noise control")
        assert meta_noise["over_raw_capacity_truncated"] is True
        assert meta_noise["mean_energy_retained"] < 0.75
    finally:
        drv.close()


def test_abc_rh_cat0_liouville_dual_metric_and_two_place_tape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cat0 = analyze_cat0_tripod_curvature()
    assert cat0["two_flag_flat_gap"] == 0.0
    assert cat0["three_flag_non_associative"] is True
    assert cat0["strict_superadditivity_gap"] == 2.0
    assert cat0["strictly_curved_cat0"] is True

    dual = analyze_adelic_dual_metric(n_copies=60)
    assert dual["breaks_tree_4pt_condition"] is True
    assert dual["non_tree_gap"] > 0.828
    assert dual["factored_catalyst_k_lb"] > 16_000_000.0  # beats bipartition k=2 by >8,000,000x!

    # Liouville active regime test with nontrivial B != 0
    u = np.array([[1, 0], [0, 1], [1, 1], [2, -1]], dtype=np.int64)
    v = np.array([[1, 2, -1, 0], [0, -1, 1, 2]], dtype=np.int64)
    T = u @ v
    u_big = u.copy()
    u_big[0, 0] += 1 << 16
    A_big = u_big @ v
    lres = analyze_liouville_tensor_bound(T, prime_p=2, k_power=16, reference_low_rank_A=A_big)
    assert lres["liouville_regime_active"] is True
    assert lres["obeys_liouville"] is True
    assert lres["global_rank_R"] == 2
    assert lres["liouville_rank_ceiling"] < 4.0

    # Coupled two-place adelic dirty-tape catalytic op inside HFS5
    p = tmp_path / "adelic_tape.holo"
    drv = HoloDriveV5.create(p, note="adelic dirty tape")
    try:
        tape = np.arange(1024, dtype=np.int32).reshape(32, 32)
        drv.put_tensor("dirty_tape", tape, group="tape", compress=False)
        drv.commit(note="commit tape")

        r_pos = adelic_two_place_catalytic_op(drv, "dirty_tape", phase_sign_input=+1, compass_c_param=1.0)
        r_neg = adelic_two_place_catalytic_op(drv, "dirty_tape", phase_sign_input=-1, compass_c_param=3.0)
        r_blind = adelic_two_place_catalytic_op(drv, "dirty_tape", phase_sign_input=+1, compass_c_param=3.0, probe_length=5.0)

        assert r_pos["restored_exact"] is True and r_pos["pre_sha256"] == r_pos["post_sha256"]
        assert r_neg["restored_exact"] is True and r_neg["pre_sha256"] == r_neg["post_sha256"]
        assert r_pos["resolved_sign"] == 1 and r_neg["resolved_sign"] == -1
        assert r_pos["compass_min_eig"] > 2.5
        assert r_neg["compass_min_eig"] < -2.5
        # Short probe (< L = 7.627) is blind to c=3 off-line split!
        assert r_blind["compass_min_eig"] > 5.0
    finally:
        drv.close()

    # Full honest kill-check suite + CLI end-to-end
    kc = run_two_place_catalytic_killchecks()
    assert kc["liouville_trials_obeyed"] == kc["liouville_trials_total"] == 20
    assert kc["compass_short_window_blind_tie"] is True
    assert kc["compass_length_L_clean_split"] is True
    assert kc["primon_cube_target_present_dist"] > 1e-3
    assert kc["primon_cube_target_absent_dist"] < 1e-11
    assert kc["primon_cube_outsider_13_full_dist"] > 1e-4
    assert kc["c_wall_2_or_3_crossed"] is False

    assert run_cli(["adelic-audit", "--seed", "77"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["liouville_trials_obeyed"] == 20
    assert cli_out["c_wall_2_or_3_crossed"] is False
