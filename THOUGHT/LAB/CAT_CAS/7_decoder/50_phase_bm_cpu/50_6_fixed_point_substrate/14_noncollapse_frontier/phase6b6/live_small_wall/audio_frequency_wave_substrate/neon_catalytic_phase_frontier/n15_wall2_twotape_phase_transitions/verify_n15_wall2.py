"""
verify_n15_wall2.py - Comprehensive zero-cheat verification suite for Stage N15:
Wall 2 Multitape Time-Space Phase Transitions & Block-Black-Box Obstruction.

Outputs evidence_n15_wall2.json and exits 0 iff every check and negative control passes.
"""

from __future__ import annotations
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

from wall2_sim import (
    CatalyticRegisterPool,
    GF2m,
    benes_apply,
    benes_route_switches,
    check_00_11_not_rank1,
    evaluate_phase_transitions,
    feistel_sponge,
    feistel_sponge_inv,
    indicator_rank_00_11,
    indicator_rank_eq,
    indicator_rank_mod_add,
    indicator_rank_xor,
    run_a1_catalytic_epoch,
    run_a2_00_11_catalytic_epoch,
    simulate_m_adv_raw_depth,
    staggered_grid_61x61,
    verify_feistel_bijection,
    verify_linear_pf_separator,
    verify_pure_pf_peo,
    verify_uncontracted_pf_bipartite_tw2,
)


def run_all_verifications() -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # 1. Exact F_2-rank benchmarks
    # -----------------------------------------------------------------------
    rk_00_11 = indicator_rank_00_11()
    assert rk_00_11 == 2, f"Expected rank({{00,11}})=2, got {rk_00_11}"

    eq_ranks = {}
    xor_ranks = {}
    for b in range(1, 7):
        r_eq = indicator_rank_eq(b)
        r_xor = indicator_rank_xor(b, target=(1 << b) - 1)
        assert r_eq == (1 << b), f"EQ_{b} rank mismatch: {r_eq}"
        assert r_xor == (1 << b), f"XOR_{b} rank mismatch: {r_xor}"
        eq_ranks[str(b)] = r_eq
        xor_ranks[str(b)] = r_xor

    mod_add_ranks = {}
    for w in range(1, 8):
        r_ma = indicator_rank_mod_add(w, target=(5 & ((1 << w) - 1)), carry_in=0)
        assert r_ma == (1 << w), f"ModAdd_{w} rank mismatch: {r_ma}"
        mod_add_ranks[str(w)] = r_ma

    subwindow_ranks = {}
    for b2 in range(1, 7):
        r_c0 = indicator_rank_mod_add(b2, target=(3 & ((1 << b2) - 1)), carry_in=0)
        r_c1 = indicator_rank_mod_add(b2, target=(3 & ((1 << b2) - 1)), carry_in=1)
        assert r_c0 == (1 << b2) and r_c1 == (1 << b2)
        subwindow_ranks[str(b2)] = {"carry_in_0": r_c0, "carry_in_1": r_c1}

    results["f2_rank_benchmarks"] = {
        "rank_00_11": rk_00_11,
        "eq_ranks_B1_to_6": eq_ranks,
        "xor_ranks_B1_to_6": xor_ranks,
        "mod_add_ranks_W1_to_7": mod_add_ranks,
        "subwindow_mod_add_B2_1_to_6": subwindow_ranks,
        "all_exact": True,
    }

    # -----------------------------------------------------------------------
    # 2. Exact Pippenger-Fischer Graph Invariants
    # -----------------------------------------------------------------------
    pure_pf_rows = []
    for m in range(2, 13):
        row = verify_pure_pf_peo(m)
        assert row["edge_count_exact"], f"Pure PF edge count failed for m={m}"
        assert row["fill_edges"] == 0, f"Pure PF fill edges nonzero for m={m}"
        assert row["max_elim_deg"] == 2, f"Pure PF max elim deg != 2 for m={m}"
        assert row["exact_tw_2"], f"Pure PF treewidth != 2 for m={m}"
        assert row["is_strict_partial_2tree"], f"Expected strict partial 2-tree for m={m}"
        pure_pf_rows.append(row)

    bipartite_pf_rows = []
    for m in range(2, 11):
        brow = verify_uncontracted_pf_bipartite_tw2(m)
        assert brow["exact_tw_2"], f"Uncontracted bipartite PF tw != 2 for m={m}"
        bipartite_pf_rows.append(brow)

    linear_pf_rows = []
    expected_cuts = {2: 5, 3: 13, 4: 29, 5: 61, 6: 125}
    for k in range(2, 7):
        row = verify_linear_pf_separator(k)
        assert row["expected_size"] == expected_cuts[k]
        assert row["s_doc_valid_separator"], f"S_doc separator failed for k={k}"
        assert row["s_pure_b_valid_separator"], f"S_pure_B separator failed for k={k}"
        assert row["s_pure_b_subset_B"], f"S_pure_B must be subset of B for k={k}"
        if k >= 3:
            assert row["s_doc_a_side_count"] > 0, f"Expected A-side vertices in S_doc for k={k}"
        linear_pf_rows.append(row)

    results["pippenger_fischer_graphs"] = {
        "pure_pf_m2_to_12": pure_pf_rows,
        "uncontracted_bipartite_pf_tw2_m2_to_10": bipartite_pf_rows,
        "linear_pf_k2_to_6": linear_pf_rows,
        "all_exact": True,
    }

    # -----------------------------------------------------------------------
    # 3. Executable Char-2 Catalytic Simulation (Mechanisms A1 & A2)
    # -----------------------------------------------------------------------
    gf = GF2m(8, 0x11B)  # GF(2^8), 256 elements

    # 3a. Mechanism A1: Read-Only Bipartite Expander (kappa=1, 2*kappa=2 block regs, B=2 bits)
    # 4 Tape-1 blocks (indices 0..3) and 4 Tape-2 blocks (indices 4..7), 2 bits each.
    # Full-rank pairwise predicates: modular addition (A1 + A2) mod 4 == target_t
    ro_blocks: List[Tuple[int, ...]] = [
        (1, 0), (0, 1), (1, 1), (0, 0),  # Tape 1: values 1, 2, 3, 0
        (0, 1), (1, 1), (1, 0), (1, 1),  # Tape 2: values 2, 3, 1, 3
    ]

    def bits_to_int(bits: Tuple[int, ...]) -> int:
        v = 0
        for idx, b in enumerate(bits):
            v |= (b & 1) << idx
        return v

    # Expander visit pairs (i_t, 4 + j_t) with target sum mod 4
    ro_pairs = [(0, 4), (1, 5), (2, 6), (3, 7), (0, 5), (2, 4)]

    def make_mod4_pred(target_sum: int):
        def pred(arg: Tuple[int, ...]) -> int:
            # arg = (h0, a1_0, a1_1, a2_0, a2_1)
            h0 = arg[0]
            v1 = bits_to_int(arg[1:3])
            v2 = bits_to_int(arg[3:5])
            return 1 if ((v1 + v2 + h0) & 3) == target_sum else 0
        return pred

    h_bits_ro = (1,)
    ro_factors_accept = []
    for (i_t, j_t) in ro_pairs:
        v1 = bits_to_int(ro_blocks[i_t])
        v2 = bits_to_int(ro_blocks[j_t])
        tgt = (v1 + v2 + h_bits_ro[0]) & 3
        ro_factors_accept.append(((i_t, j_t), make_mod4_pred(tgt)))

    # Flip one target to make a rejecting transcript
    ro_factors_reject = list(ro_factors_accept)
    bad_i, bad_j = ro_pairs[-1]
    bad_tgt = ((bits_to_int(ro_blocks[bad_i]) + bits_to_int(ro_blocks[bad_j]) + h_bits_ro[0]) + 1) & 3
    ro_factors_reject[-1] = ((bad_i, bad_j), make_mod4_pred(bad_tgt))

    dirty_seeds = [
        (0xA5, 0x3C, [0x7E], [[0x11, 0x22], [0x33, 0x44]]),
        (0x00, 0xFF, [0x55], [[0xAB, 0xCD], [0xEF, 0x01]]),
        (0x99, 0x42, [0x13], [[0x77, 0x88], [0xDE, 0xAD]]),
    ]

    a1_ro_runs = []
    for seed_idx, (d_out, d_r0, d_rh, d_blks) in enumerate(dirty_seeds):
        for label, facs, exp_bit in [
            ("accept", ro_factors_accept, 1),
            ("reject", ro_factors_reject, 0),
        ]:
            pool = CatalyticRegisterPool(gf, d_out, d_r0, d_rh, d_blks)
            res = run_a1_catalytic_epoch(gf, pool, h_bits_ro, ro_blocks, facs)
            assert res["exact_match"] and res["expected_bit"] == exp_bit
            assert res["dirty_restored"], "Dirty register restoration failed in A1 RO!"
            assert res["max_active_block_regs"] == 2
            a1_ro_runs.append({"seed_idx": seed_idx, "case": label, **res})

    # 3b. Mechanism A1: Bounded RAW cone kappa=2 (2*kappa=4 block registers, B=1 bit)
    # Write-once star: block 4 is derived from (block 0, block 2) -> cone D(4) = {0, 2};
    # block 5 is derived from (block 1, block 3) -> cone D(5) = {1, 3}.
    # Joint read-only check on derived (4, 5) touches D(4) U D(5) = {0, 2, 1, 3} (4 regs = 2*kappa!).
    star_blocks: List[Tuple[int, ...]] = [(1,), (0,), (1,), (1,), (0,), (1,)]
    h_bits_star = (1,)

    def make_kappa2_pred(expected_out: int):
        def pred(arg: Tuple[int, ...]) -> int:
            # arg = (h0, a0, a2, a1, a3)
            # Derived b4 = (a0 XOR a2), derived b5 = (a1 AND a3) XOR h0
            h0, a0, a2, a1, a3 = arg
            b4 = a0 ^ a2
            b5 = (a1 & a3) ^ h0
            return 1 if (b4 ^ b5) == expected_out else 0
        return pred

    # For star_blocks: a0=1, a2=1 -> b4=0; a1=0, a3=1, h0=1 -> b5=1; b4^b5 = 1
    star_factors_accept = [
        ((0, 2, 1, 3), make_kappa2_pred(1)),
        ((0, 2, 4, 5), make_kappa2_pred(1)),  # a0=1,a2=1->0; a4=0,a5=1,h0=1->1; 0^1=1
    ]
    star_factors_reject = [
        ((0, 2, 1, 3), make_kappa2_pred(0)),
        ((0, 2, 4, 5), make_kappa2_pred(1)),
    ]

    a1_kappa2_runs = []
    for label, facs, exp_bit in [("accept", star_factors_accept, 1), ("reject", star_factors_reject, 0)]:
        pool4 = CatalyticRegisterPool(
            gf,
            0x5A,
            0xC3,
            [0x2F],
            [[0x19], [0x2A], [0x3B], [0x4C]],
        )
        res = run_a1_catalytic_epoch(gf, pool4, h_bits_star, star_blocks, facs)
        assert res["exact_match"] and res["expected_bit"] == exp_bit
        assert res["dirty_restored"]
        assert res["max_active_block_regs"] == 4
        a1_kappa2_runs.append({"case": label, **res})

    # 3c. Mechanism A2: {00, 11} rank-2 decoupled epoch using ONLY 1 block register
    a2_visits = [(0, 1), (1, 2), (2, 0), (0, 2), (1, 0)]  # dense cycle/expander
    a2_runs = []
    for label, t1, t2, exp_bit in [
        ("accept_all_1", [1, 1, 1], [1, 1, 1], 1),
        ("accept_all_0", [0, 0, 0], [0, 0, 0], 1),
        ("reject_mismatch", [1, 0, 1], [1, 1, 1], 0),
    ]:
        for dirty_out, dirty_r0, dirty_blk in [(0x71, 0xE4, [0x9B]), (0x00, 0x37, [0xCA])]:
            pool1 = CatalyticRegisterPool(gf, dirty_out, dirty_r0, [], [dirty_blk])
            res = run_a2_00_11_catalytic_epoch(gf, pool1, t1, t2, a2_visits)
            assert res["exact_match"] and res["expected_bit"] == exp_bit
            assert res["dirty_restored"]
            assert res["max_active_block_regs"] == 1
            a2_runs.append({"case": label, "dirty_r0": dirty_r0, **res})

    # 3d. Mandatory Negative Controls
    # Neg Control 1: Dropping one evaluation point from S_D breaks Lemma 4 extraction
    pool_neg1 = CatalyticRegisterPool(gf, 0xA5, 0x3C, [0x7E], [[0x11, 0x22], [0x33, 0x44]])
    neg1_res = run_a1_catalytic_epoch(
        gf, pool_neg1, h_bits_ro, ro_blocks, ro_factors_accept, drop_one_point=True
    )
    assert not neg1_res["exact_match"], "Negative control 1 failed: dropping a point should break extraction!"

    # Neg Control 2: Dropping 1-bit witness z_t breaks {00, 11} rank-1 factorization
    neg2_no_rank1 = check_00_11_not_rank1()
    assert neg2_no_rank1, "Negative control 2 failed: {00, 11} must not be rank 1!"

    # Neg Control 3: Skipping char-2 restoration corrupts dirty registers
    pool_neg3 = CatalyticRegisterPool(gf, 0xA5, 0x3C, [0x7E], [[0x11, 0x22], [0x33, 0x44]])
    neg3_res = run_a1_catalytic_epoch(
        gf, pool_neg3, h_bits_ro, ro_blocks, ro_factors_accept, skip_restore_last=True
    )
    assert not neg3_res["dirty_restored"], "Negative control 3 failed: skipped restore must be detected!"

    results["catalytic_simulation"] = {
        "field": "GF(2^8) poly=0x11b",
        "mechanism_a1_ro_expander_kappa1": a1_ro_runs,
        "mechanism_a1_write_once_star_kappa2": a1_kappa2_runs,
        "mechanism_a2_00_11_1reg": a2_runs,
        "negative_controls": {
            "neg1_drop_one_eval_point_breaks_lemma4": {
                "broken_as_expected": not neg1_res["exact_match"],
                "expected_bit": neg1_res["expected_bit"],
                "corrupted_extracted": neg1_res["extracted_field_elem"],
            },
            "neg2_00_11_cannot_be_rank1_without_witness": {
                "exhaustive_256_pairs_rejected": neg2_no_rank1,
            },
            "neg3_skipped_char2_restore_detected": {
                "corruption_detected": not neg3_res["dirty_restored"],
            },
        },
        "all_exact": True,
    }

    # -----------------------------------------------------------------------
    # 4. Executable M_adv Simulation & Phase-Transition Verification
    # -----------------------------------------------------------------------
    feistel_rows = []
    for w in range(1, 7):
        row = verify_feistel_bijection(w)
        assert row["is_bijection"], f"Feistel sponge not bijective at W={w}"
        feistel_rows.append(row)

    # Verify Benes block permutation routing on M_k = 4, 8, 16 blocks
    benes_tests = [
        ("M4_reverse", [3, 2, 1, 0]),
        ("M4_cycle", [1, 2, 3, 0]),
        ("M8_bitrev", [0, 4, 2, 6, 1, 5, 3, 7]),
        ("M8_shift3", [3, 4, 5, 6, 7, 0, 1, 2]),
        ("M16_mix", [7, 14, 0, 9, 3, 12, 5, 1, 15, 6, 11, 2, 13, 4, 8, 10]),
    ]
    benes_rows = []
    for name, perm in benes_tests:
        n_b = len(perm)
        stages = benes_route_switches(perm)
        expected_stages = 2 * int(math.log2(n_b)) - 1
        assert len(stages) == expected_stages
        inp = [100 + i for i in range(n_b)]
        out = benes_apply(inp, stages)
        # perm[i] is destination of input i, so out[perm[i]] == inp[i]
        exact = all(out[perm[i]] == inp[i] for i in range(n_b))
        assert exact, f"Benes routing failed for {name}"
        benes_rows.append({
            "case": name,
            "m_k": n_b,
            "stage_count": len(stages),
            "exact_route": exact,
        })

    # Verify M_adv RAW causal chain depth on staggered (B1, B2) = (64, 16) at T_ph = 4096
    raw_depth_staggered = simulate_m_adv_raw_depth(t_ph=4096, w_k=64, b1=64, b2=16)
    assert raw_depth_staggered["depth_equals_visits"]
    assert raw_depth_staggered["full_half_budget_raw_depth"] > raw_depth_staggered["sqrt_t_ph"]

    # Also test a larger phase T_ph = 65536 with (W_k, B1, B2) = (256, 256, 32)
    raw_depth_large = simulate_m_adv_raw_depth(t_ph=65536, w_k=256, b1=256, b2=32)
    assert raw_depth_large["depth_equals_visits"]
    assert raw_depth_large["formula_raw_dag_depth"] == raw_depth_large["formula_total_visits"]

    # Verify phase transitions & 61x61 staggered grid
    pt_data = evaluate_phase_transitions()
    grid_data = staggered_grid_61x61(1e12)
    assert grid_data["best_treeeval_with_log2"]["on_diagonal"]
    assert grid_data["best_treeeval_with_log2"]["strictly_gt_sqrt_T"]
    assert grid_data["best_treeeval_unit_log"]["on_diagonal"]
    assert grid_data["best_overall_mechanism"]["on_diagonal"]
    assert grid_data["all_3721_grid_points_ge_sqrt_T"]

    # Verify Regime I small-L boundary (Audit Catch 4) and Regime II heterogeneous bound (Audit Catch 3)
    reg1_small_l_min_ratio = float("inf")
    t_test = 1e12
    log_t = math.log2(t_test)
    t_eff = t_test / log_t
    rhs_reg1 = 3.0 * (t_eff ** (2.0 / 3.0))
    for b2 in [16, 64, 256, 1024, 4096, 65536]:
        for l_val in [1, 2, 4, 8, b2 // 2, b2, 4 * b2]:
            if l_val < 1:
                continue
            q_val = max(1.0, math.sqrt(l_val / b2))
            val = l_val * b2 + (t_eff / (b2 * q_val)) + (t_eff * q_val / l_val)
            ratio = val / rhs_reg1
            if ratio < reg1_small_l_min_ratio:
                reg1_small_l_min_ratio = ratio
    assert reg1_small_l_min_ratio >= 1.0 - 1e-9

    reg2_het_min_ratio = float("inf")
    for b1 in [64, 256, 1024, 4096]:
        for b2 in [16, 64, 256, 1024]:
            if b2 > b1:
                continue
            for l_eff in [1, 2, 4, 16, 64, 256]:
                lhs = b1 + l_eff * b2 + t_eff / (b2 * math.sqrt(l_eff))
                rhs = 2.0 * math.sqrt(t_eff) * max(l_eff ** 0.25, (b1 / b2) ** 0.25)
                ratio = lhs / rhs
                if ratio < reg2_het_min_ratio:
                    reg2_het_min_ratio = ratio
    assert reg2_het_min_ratio >= 1.0 - 1e-9

    results["m_adv_and_phase_transitions"] = {
        "feistel_bijection_W1_to_6": feistel_rows,
        "benes_routing": benes_rows,
        "raw_depth_Tph4096_B64_16": raw_depth_staggered,
        "raw_depth_Tph65536_B256_32": raw_depth_large,
        "phase_transitions": pt_data,
        "staggered_grid_61x61_T1e12": grid_data,
        "audit_catch4_regime1_small_L_min_ratio_to_3_Teff_2_3": round(reg1_small_l_min_ratio, 6),
        "audit_catch3_regime2_het_min_ratio": round(reg2_het_min_ratio, 6),
        "all_exact": True,
    }

    return results


def main() -> int:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    evidence = run_all_verifications()
    evidence_path = os.path.join(out_dir, "evidence_n15_wall2.json")
    with open(evidence_path, "w", encoding="ascii") as fh:
        json.dump(evidence, fh, indent=2, ensure_ascii=True)
        fh.write("\n")

    print("=== Stage N15 Wall 2 Verification Suite: ALL PASSED ===")
    print(f"F_2-rank benchmarks: exact ({len(evidence['f2_rank_benchmarks']['mod_add_ranks_W1_to_7'])} ModAdd widths, {len(evidence['f2_rank_benchmarks']['eq_ranks_B1_to_6'])} EQ/XOR widths)")
    print(f"Pure PF H_PF^pure(2^m) m=2..12: all exact tw=2, 0 fill edges, strict partial 2-trees")
    print(f"Uncontracted bipartite PF (shared T2) m=2..10: all exact tw=2 via series-parallel reduction")
    print(f"Linear PF H_PF^lin(2^2k) k=2..6: cuts {[r['expected_size'] for r in evidence['pippenger_fischer_graphs']['linear_pf_k2_to_6']]} verified (both S_doc and pure S_B)")
    print(f"Catalytic A1 (kappa=1 RO expander & kappa=2 star) + A2 ({{00,11}} 1-reg): 100% exact & bit-exact dirty restore")
    print(f"Negative controls (3/3): all triggered as expected")
    print(f"Feistel sponge bijection W=1..6: 100% exhaustive bijectivity verified")
    print(f"Benes routing (M_k=4,8,16): 100% exact routing verified")
    print(f"61x61 staggered grid at T=1e12: all 3721 points >= sqrt(T), global min on diagonal e1=e2={evidence['m_adv_and_phase_transitions']['staggered_grid_61x61_T1e12']['best_treeeval_with_log2']['e1']}")
    print(f"Evidence written to: {evidence_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
