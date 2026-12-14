"""Finite point evaluators for CAT_CAS compass_wall_bridge records CW-01..CW-07."""
from __future__ import annotations

from fractions import Fraction

from .costs import Point, PointResult


def _in_range(value: Fraction, lo: Fraction, hi: Fraction) -> bool:
    return lo <= value <= hi


def _is_int_in_range(value: Fraction, lo: int, hi: int) -> bool:
    return value.denominator == 1 and lo <= value.numerator <= hi


def cw01_relay(src: Point, p: Point) -> PointResult | None:
    if src["recovered"] != 16 or src["extra_bits"] != 1:
        return None
    d = p["max_depth_d"]
    word_len = 4 * d
    if d != 4 or word_len != p["linear_word_len_4d"] or p["barrington_4_pow_d"] != 4**4:
        raise ValueError("Unexpected CW-01 relay parameters")
    return {
        "restoration_fidelity": Fraction(1),
        "relay_depth_d": d,
        "controlled_word_len": word_len,
        "s5_commutator_4pass_max_rate": Fraction(4, 25),
    }, (p["barrington_4_pow_d"], p["dirty_gf2_and_min_len"], p["dh_max_ring_size"])


def cw02_dihedral(src: Point, p: Point) -> PointResult | None:
    fid, d = src["restoration_fidelity"], src["relay_depth_d"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1)) and _is_int_in_range(d, 1, 8)):
        return None
    return {
        "restoration_fidelity": fid,
        "sealed_separation_rate": Fraction(0),
        "legal_shift_separation_rate": Fraction(1),
        "untrusted_flip_rate": Fraction(1),
    }, (p["moduli_count"], p["total_orientation_trials"], p["total_sealed_trials"])


def cw03_quotient(src: Point, p: Point) -> PointResult | None:
    fid, legal = src["restoration_fidelity"], src["legal_shift_separation_rate"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1))
            and _in_range(legal, Fraction(99, 100), Fraction(1))):
        return None
    s5_order = p["s5_group_order"]
    pair_states = p["treeeval_pair_states"]
    layer1 = p["treeeval_layer1_image"]
    return {
        "s5_pingpong_saturation_ratio": s5_order / s5_order,
        "coupled_2tape_saturation_ratio": s5_order / s5_order,
        "treeeval_image_saturation_ratio": layer1 / layer1,
        "abelian_collapse_ratio": Fraction(1) / pair_states,
    }, (s5_order, pair_states, layer1)


def cw04_adaptive(src: Point, p: Point) -> PointResult | None:
    fid, d = src["restoration_fidelity"], src["relay_depth_d"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1)) and _is_int_in_range(d, 1, 8)):
        return None
    mux_ratio = round(Fraction(2, 3), 6)
    and_s = Fraction(4) - Fraction(1, 2**6)
    return {
        "restoration_fidelity": fid,
        "clean_vs_dirty_t3_gap": Fraction(1),
        "mux_adaptive_vs_fixed_ratio": mux_ratio,
        "and_s_expected_calls": and_s,
    }, (
        p["z3_s8_bijection_order"],
        p["t2_z2_f3_adaptive_exact"],
        p["m2_f2_x2_00_exact"],
        p["ind_max_h"],
    )


def cw05_finite(src: Point, p: Point) -> PointResult | None:
    fid, and_s = src["restoration_fidelity"], src["and_s_expected_calls"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1))
            and _in_range(and_s, Fraction(2), Fraction(4))):
        return None
    return {
        "restoration_fidelity": fid,
        "direct_ed_ops_per_n": Fraction(4),
        "single_hash_m2n_fp_rate": Fraction(1),
    }, (
        p["max_direct_n"],
        p["max_3sum_n"],
        p["mersenne_q_bits"],
        p["hash_repeats_r"],
    )


def cw05_tradeoff(src: Point, p: Point) -> PointResult | None:
    fid = src["restoration_fidelity"]
    ops = src["direct_ed_ops_per_n"]
    fp = src["single_hash_m2n_fp_rate"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1))
            and ops == Fraction(4)
            and _in_range(fp, Fraction(95, 100), Fraction(1))):
        return None
    return {
        "restoration_fidelity": fid,
        "direct_ed_ops_per_n": ops,
        "linear_scat_time_exponent": Fraction(151, 100),
        "quadratic_scat_time_exponent": Fraction(103, 100),
        "single_hash_m2n_fp_rate": fp,
    }, (p["theory_linear_exp"], p["theory_quadratic_exp"])


def cw06_universal(src: Point, p: Point) -> PointResult | None:
    fid, gap = src["restoration_fidelity"], src["clean_vs_dirty_t3_gap"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1)) and gap == Fraction(1)):
        return None
    t3_calls = Fraction(3)
    worst = p["and3_hybrid_worst_calls"]
    return {
        "restoration_fidelity": fid,
        "universal_t3_calls": t3_calls,
        "s3_t3_3d1c_solutions": Fraction(0),
        "and3_hybrid_worst_calls": worst,
        "and3_hybrid_avg_calls": (Fraction(2) + worst) / 2,
    }, (
        p["max_universal_s"],
        p["total_universal_states_verified"],
        p["gl4_quotient_classes_audited"],
    )


def cw07_adversary(src: Point, p: Point) -> PointResult | None:
    fid = src["restoration_fidelity"]
    lin_exp = src["linear_scat_time_exponent"]
    fp = src["single_hash_m2n_fp_rate"]
    if not (_in_range(fid, Fraction(99, 100), Fraction(1))
            and _in_range(lin_exp, Fraction(135, 100), Fraction(165, 100))
            and _in_range(fp, Fraction(99, 100), Fraction(1))):
        return None
    return {
        "restoration_fidelity": fid,
        "crt_adversary_time_exponent": Fraction(198, 100),
        "rand_on_adversary_time_exponent": lin_exp,
        "short_family_adv_fp_rate": fp,
        "eisenstein_d2_gap": Fraction(0),
    }, (
        p["max_n"],
        p["linear_scat_factor"],
        p["rand_hash_repeats"],
        p["eisenstein_d2_value"],
    )
