#!/usr/bin/env python3
"""Exact amortization and cost-weight phase diagrams for Compass orbit.md
(S*a*rev(S) + equality-only decoder) and Compass's open 4-letter online
receiver-shift transfer test (COMPASS-20261221050725 & 065325).

FRAME: bridge
CONSTRUCTION INPUTS: read-only orbit_proof.recover/oracle, bundle.learned/Compiler, Wave 43B GaugeCompiler, synthetic stack partitions n=8..64, and online 4-letter sign-flip streams M=10..500
VERIFICATION INPUTS: exact pulse/read phase diagram, amortization breakeven (C_read*, M*), and online 4-letter composed vs single-swap transfer totals
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave44b_orbit_and_bundle_phase_diagram.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Exact amortization and cost-weight phase diagrams for Compass orbit.md (S*a*rev(S)) and online 4-letter receiver-shift transfer (COMPASS-20261221050725 & 065325)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact software cost-scaling and online transfer simulations
Research-Gate: diagnostic amortization and crossover proof for Compass orbit and bundle transfer
"""
import json
import math
from pathlib import Path
from random import Random
import sys

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
KR = HERE.parents[1] / "knowability_reports"
OUT = HERE / "compass_wave44b_orbit_and_bundle_phase_diagram_results.json"

sys.path.insert(0, str(KR))
sys.path.insert(0, str(HERE))
from bundle import Compiler, learned  # noqa: E402
from chord import admissible  # noqa: E402
from orbit_proof import recover  # noqa: E402
from compass_wave43b_gauge_covariant_handoff import (  # noqa: E402
    GaugeCompiler,
    SUPPORTS,
    sign_flip,
)

# Recorded one-time discovery/bank tax from orbit.md ("What it cost"):
# 137 original + 523 bank = 660 reads; 774 original + 5,054 bank = 5,828 pulses.
ORBIT_TAX_READS = 137 + 523
ORBIT_TAX_PULSES = 774 + 5054
N_VALUES = (8, 16, 32, 64)
PARTITIONS = (
    "all_same",
    "all_independent",
    "balanced_k2",
    "balanced_k4",
    "sqrt_clusters",
    "half_pairs",
)
MAPS_PER_CELL = 16


def make_partition_labels(n, kind):
    if kind == "all_same":
        return [0] * n
    if kind == "all_independent":
        return list(range(n))
    if kind == "balanced_k2":
        c = 2
    elif kind == "balanced_k4":
        c = 4
    elif kind == "sqrt_clusters":
        c = max(2, int(round(math.sqrt(n))))
    elif kind == "half_pairs":
        c = n // 2
    else:
        raise ValueError("unknown partition kind: " + kind)
    return [i % c for i in range(n)]


def run_direct_pair_insertion(labels):
    """Maintain 1 representative per discovered stack; test b r_i b (1 read, 6 pulses)."""
    reps = []
    reads = 0
    for idx, lab in enumerate(labels):
        matched = False
        for r in reps:
            reads += 1
            if lab == labels[r]:
                matched = True
                break
        if not matched:
            reps.append(idx)
    return reads, 6 * reads


def run_screen_then_pair_insertion(labels):
    """Run 1 all-independent screen (1 read, 2*(2*n-1) pulses); if fails, run pair insertion."""
    n = len(labels)
    screen_reads = 1
    screen_pulses = 2 * (2 * n - 1)
    if len(set(labels)) == n:
        return screen_reads, screen_pulses
    r, p = run_direct_pair_insertion(labels)
    return screen_reads + r, screen_pulses + p


def run_orbit_equality_map(labels, tokens, known):
    """Run Compass's exact orbit_proof.recover on one fresh map, sharing ONLY
    the opaque token->count cache `known` across maps (zero partition leakage!)."""
    n = len(labels)
    unclassified = list(range(n))
    reads = 0
    pulses = 0
    groups_found = []

    while unclassified:
        anchor = unclassified[0]
        rest = unclassified[1:]
        if not rest:
            groups_found.append([anchor])
            unclassified = []
            break
        bits = tuple(int(labels[b] == labels[anchor]) for b in rest)

        def read(lo, hi):
            nonlocal reads, pulses
            m = hi - lo
            reads += 1
            pulses += 2 * (2 * m + 1)
            return tokens[sum(bits[lo:hi])]

        rec = recover(len(rest), read, tokens[0], known)
        assert rec == bits
        grp = [anchor]
        next_unclassified = []
        for b, flag in zip(rest, rec):
            if flag:
                grp.append(b)
            else:
                next_unclassified.append(b)
        groups_found.append(grp)
        unclassified = next_unclassified

    # Verify exact partition recovery
    recovered = {}
    for gid, grp in enumerate(groups_found):
        for b in grp:
            recovered[b] = gid
    for i in range(n):
        for j in range(i + 1, n):
            assert (recovered[i] == recovered[j]) == (labels[i] == labels[j])
    return reads, pulses


def compute_breakeven(p_orb, r_orb, p_base, r_base):
    """Solve p_orb + C * r_orb < p_base + C * r_base for C >= 0."""
    dr = r_base - r_orb
    dp = p_orb - p_base
    if dr > 0:
        if dp <= 0:
            return {"feasible": True, "c_read_min": 0.0, "wins_at_zero": True}
        return {"feasible": True, "c_read_min": round(dp / dr, 4), "wins_at_zero": False}
    if dr == 0:
        return {"feasible": dp < 0, "c_read_min": 0.0 if dp < 0 else None, "wins_at_zero": dp < 0}
    return {"feasible": False, "c_read_min": None, "wins_at_zero": False}


def run_part1_orbit_phase_diagram():
    records = []
    pure_pulse_wins_vs_both = 0
    read_wins_vs_both = 0
    read_wins_vs_pair = 0

    for n in N_VALUES:
        tokens = [object() for _ in range(n + 1)]
        for kind in PARTITIONS:
            base_labels = make_partition_labels(n, kind)
            rng = Random(440000 + 100 * n + PARTITIONS.index(kind))
            maps_labels = []
            for _ in range(MAPS_PER_CELL):
                perm = list(base_labels)
                rng.shuffle(perm)
                maps_labels.append(perm)

            dp_r, dp_p = [], []
            si_r, si_p = [], []
            orb_r, orb_p = [], []
            known = {tokens[0]: 0}

            for mi, labs in enumerate(maps_labels):
                r1, p1 = run_direct_pair_insertion(labs)
                r2, p2 = run_screen_then_pair_insertion(labs)
                r3, p3 = run_orbit_equality_map(labs, tokens, known)
                if mi == 0:
                    # One-time neutral anchor reading to learn t(0)
                    r3 += 1
                    p3 += 2
                dp_r.append(r1)
                dp_p.append(p1)
                si_r.append(r2)
                si_p.append(p2)
                orb_r.append(r3)
                orb_p.append(p3)

            dp_rm = sum(dp_r) / float(MAPS_PER_CELL)
            dp_pm = sum(dp_p) / float(MAPS_PER_CELL)
            si_rm = sum(si_r) / float(MAPS_PER_CELL)
            si_pm = sum(si_p) / float(MAPS_PER_CELL)
            orb_cold_r, orb_cold_p = float(orb_r[0]), float(orb_p[0])
            orb_ss_r = sum(orb_r[1:]) / float(MAPS_PER_CELL - 1)
            orb_ss_p = sum(orb_p[1:]) / float(MAPS_PER_CELL - 1)

            best_base_p = min(dp_pm, si_pm)
            best_base_r = min(dp_rm, si_rm)
            wins_pure_pulse = orb_ss_p < best_base_p
            wins_reads_both = orb_ss_r < best_base_r
            if wins_pure_pulse:
                pure_pulse_wins_vs_both += 1
            if wins_reads_both:
                read_wins_vs_both += 1
            if orb_ss_r < dp_rm:
                read_wins_vs_pair += 1

            be_pair = compute_breakeven(orb_ss_p, orb_ss_r, dp_pm, dp_rm)
            be_screen = compute_breakeven(orb_ss_p, orb_ss_r, si_pm, si_rm)
            if be_pair["feasible"] and be_screen["feasible"]:
                c_both = max(be_pair["c_read_min"], be_screen["c_read_min"])
            else:
                c_both = None

            # Amortization horizon M* to repay Orbit's recorded one-time discovery tax
            # (660 reads, 5,828 pulses) at C_read in {0, 20, 50, 100}
            amort = {}
            for c_read in (0, 20, 50, 100):
                tax = ORBIT_TAX_PULSES + c_read * ORBIT_TAX_READS
                cost_orb = orb_ss_p + c_read * orb_ss_r
                cost_best_base = min(dp_pm + c_read * dp_rm, si_pm + c_read * si_rm)
                gain_per_map = cost_best_base - cost_orb
                if gain_per_map > 0:
                    m_star = int(math.ceil(tax / gain_per_map))
                else:
                    m_star = None
                amort["C_read_" + str(c_read)] = {
                    "gain_per_map": round(gain_per_map, 3),
                    "M_star_to_repay_orbit_tax": m_star,
                }

            records.append(
                {
                    "n": n,
                    "partition": kind,
                    "stacks": len(set(base_labels)),
                    "direct_pair_insertion": {
                        "reads_per_map": round(dp_rm, 3),
                        "pulses_per_map": round(dp_pm, 3),
                    },
                    "screen_then_pair_insertion": {
                        "reads_per_map": round(si_rm, 3),
                        "pulses_per_map": round(si_pm, 3),
                    },
                    "orbit_equality_halving": {
                        "cold_map1_reads": orb_cold_r,
                        "cold_map1_pulses": orb_cold_p,
                        "steady_reads_per_map": round(orb_ss_r, 3),
                        "steady_pulses_per_map": round(orb_ss_p, 3),
                        "known_counts_learned": len(known) - 1,
                    },
                    "ratios_steady_vs_best_baseline": {
                        "pulse_ratio_vs_screen_insert": round(orb_ss_p / si_pm, 4),
                        "pulse_ratio_vs_direct_pair": round(orb_ss_p / dp_pm, 4),
                        "read_ratio_vs_screen_insert": round(orb_ss_r / si_rm, 4),
                        "read_ratio_vs_direct_pair": round(orb_ss_r / dp_rm, 4),
                    },
                    "wins_pure_pulses_vs_both": wins_pure_pulse,
                    "wins_reads_vs_both": wins_reads_both,
                    "breakeven_c_read_vs_direct_pair": be_pair["c_read_min"],
                    "breakeven_c_read_vs_screen_insert": be_screen["c_read_min"],
                    "breakeven_c_read_vs_both": c_both,
                    "amortization_of_recorded_orbit_tax": amort,
                }
            )

    return {
        "recorded_orbit_discovery_tax": {
            "reads": ORBIT_TAX_READS,
            "pulses": ORBIT_TAX_PULSES,
            "source": "orbit.md (137+523 reads, 774+5054 pulses)",
        },
        "summary": {
            "total_cells": len(records),
            "pure_pulse_wins_vs_both_baselines": pure_pulse_wins_vs_both,
            "read_wins_vs_both_baselines": read_wins_vs_both,
            "read_wins_vs_direct_pair": read_wins_vs_pair,
            "pure_pulse_conclusion": (
                "At C_read=0 (pure pulses), S*a*rev(S) equality halving beats direct pair "
                "and screen+insert ONLY on degenerate single-cluster all_same (c=1: 4n-2 vs 6n-6 "
                "once cached), and wins 0/16 on all nontrivial multi-stack partitions (2<=c<=n/2) "
                "up to n=64 because each query of size m pays 2*(2*m+1) pulses. Under read-costed "
                "meters (C_read > C_read*), it wins all 16/16 nontrivial multi-stack cells plus all_same."
            ),
        },
        "records": records,
    }


def eval_support_costs(f_mix):
    """Compute exact per-support source query depth and per-world handoff lists
    for shared_convention, single-swap unknown_sign_flip, and composed unknown_sign_flip."""
    comp_shared = Compiler(f_mix)
    gc_flip = GaugeCompiler(f_mix, "unknown_sign_flip", max_k=6)

    # Precompute admissible program sets for all 128 worlds in F_mix
    adm = [frozenset(admissible(dict(enumerate(w)))) for w in f_mix]
    flip_idx = [f_mix.index(sign_flip(w)) for w in f_mix]

    per_support = {}
    composed_win_supports = []

    for sup in SUPPORTS:
        t_sh = comp_shared.compile(sup, "fused")
        assert t_sh is not None
        d_sh = t_sh["depth"]
        ds_flip, _ = gc_flip.compile_depth(sup, "single")
        df_flip, _ = gc_flip.compile_depth(sup, "fused")
        assert ds_flip is not None and df_flip is not None
        if df_flip < ds_flip:
            composed_win_supports.append(sup)

        # Map each world index -> its shared handoff list and its sign-flip gauge list
        sh_groups = comp_shared.group(sup)
        shared_list = [None] * len(f_mix)
        for cell in sh_groups.values():
            k = next(k for k in range(1, 5) if comp_shared.cover(cell, k))
            handoff = comp_shared.cover(cell, k)
            for i in range(len(f_mix)):
                if (cell >> i) & 1:
                    shared_list[i] = handoff

        fl_groups = gc_flip.group(sup)
        flip_list = [None] * len(f_mix)
        for cell in fl_groups.values():
            rm = gc_flip.expand(cell)
            k, progs = gc_flip.min_cover(rm, max_k=6)
            _, _, _, order = gc_flip.best_attempt_stats(progs, cell)
            for i in range(len(f_mix)):
                if (cell >> i) & 1:
                    flip_list[i] = order

        per_support[sup] = {
            "depth_shared": d_sh,
            "depth_flip_single": ds_flip,
            "depth_flip_composed": df_flip,
            "shared_list": shared_list,
            "flip_list": flip_list,
        }

    return per_support, composed_win_supports, adm, flip_idx


def simulate_online_4letter(per_support, supports, adm, flip_idx, m_len, flip_start, seed):
    """Live online simulation over M sequential transfers per support (actual F_mix worlds)."""
    rng = Random(seed)
    n_worlds = len(adm)
    totals = {
        name: {
            "source_queries": 0,
            "receiver_attempts": 0,
            "failed_episodes": 0,
            "successful_episodes": 0,
        }
        for name in ("shared_convention_compass", "online_single_swap_gauge", "online_composed_gauge")
    }

    for sup in supports:
        info = per_support[sup]
        seq = [rng.randrange(n_worlds) for _ in range(m_len)]

        for strat in totals:
            shifted_detected = False
            for ep, wi in enumerate(seq):
                recv_i = flip_idx[wi] if ep >= flip_start else wi
                recv_adm = adm[recv_i]

                if strat == "shared_convention_compass" or not shifted_detected:
                    src_q = info["depth_shared"]
                    progs = info["shared_list"][wi]
                elif strat == "online_single_swap_gauge":
                    src_q = info["depth_flip_single"]
                    progs = info["flip_list"][wi]
                else:
                    src_q = info["depth_flip_composed"]
                    progs = info["flip_list"][wi]

                totals[strat]["source_queries"] += src_q
                hit = False
                for step, p in enumerate(progs, 1):
                    totals[strat]["receiver_attempts"] += 1
                    if p in recv_adm:
                        hit = True
                        break
                if hit:
                    totals[strat]["successful_episodes"] += 1
                else:
                    totals[strat]["failed_episodes"] += 1
                    if strat != "shared_convention_compass":
                        # Online trigger from scalar 0 consequence on all shared programs:
                        # switch to sign-flip gauge compiler for all subsequent episodes.
                        shifted_detected = True

    out = {}
    total_eps = len(supports) * m_len
    for strat, t in totals.items():
        comb = t["source_queries"] + t["receiver_attempts"]
        out[strat] = {
            **t,
            "combined_queries_plus_attempts": comb,
            "combined_per_episode": round(comb / float(total_eps), 4),
            "source_per_episode": round(t["source_queries"] / float(total_eps), 4),
            "receiver_per_episode": round(t["receiver_attempts"] / float(total_eps), 4),
            "failure_rate": round(t["failed_episodes"] / float(total_eps), 6),
        }
    out["composed_savings_vs_single_total"] = (
        out["online_single_swap_gauge"]["combined_queries_plus_attempts"]
        - out["online_composed_gauge"]["combined_queries_plus_attempts"]
    )
    out["composed_source_reduction_pct_vs_single"] = round(
        100.0
        * (
            out["online_single_swap_gauge"]["source_queries"]
            - out["online_composed_gauge"]["source_queries"]
        )
        / float(out["online_single_swap_gauge"]["source_queries"]),
        2,
    )
    return out


def run_part2_online_bundle_transfer():
    _f_neg, f_mix = tuple(learned())
    per_support, win34, adm, flip_idx = eval_support_costs(f_mix)
    assert len(SUPPORTS) == 42 and len(win34) == 34

    records = []
    for m_len in (10, 25, 50, 100, 250, 500):
        for flip_mode, flip_start in (("episode_0", 0), ("mid_stream", m_len // 2)):
            for subset_name, sups in (("composed_wins_34", win34), ("all_42", SUPPORTS)):
                seed = 440200 + 1000 * m_len + (0 if flip_mode == "episode_0" else 500) + len(sups)
                res = simulate_online_4letter(per_support, sups, adm, flip_idx, m_len, flip_start, seed)
                records.append(
                    {
                        "M": m_len,
                        "flip_mode": flip_mode,
                        "flip_start_episode": flip_start,
                        "support_subset": subset_name,
                        "support_count": len(sups),
                        "results": res,
                    }
                )
    return {
        "family": "F_mix (128 learned Chord signatures)",
        "supports_total": len(SUPPORTS),
        "supports_composed_beats_single": len(win34),
        "records": records,
    }


def main():
    p1 = run_part1_orbit_phase_diagram()
    p2 = run_part2_online_bundle_transfer()
    payload = {
        "schema": "compass_wave44b_orbit_and_bundle_phase_diagram_v1",
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "moonshot_branch": "birth_of_a_compass",
        "branch_status": "OPEN",
        "off_moonshot": "finite exact software cost-scaling and online transfer simulations",
        "research_gate": "diagnostic amortization and crossover proof for Compass orbit and bundle transfer",
        "part1_orbit_phase_diagram": p1,
        "part2_online_bundle_transfer": p2,
    }
    OUT.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    print("44B_CLEAN_OK")
    print("Part1 summary:", json.dumps(p1["summary"]))
    for r in p1["records"]:
        if r["n"] in (16, 64):
            dp = r["direct_pair_insertion"]
            si = r["screen_then_pair_insertion"]
            ob = r["orbit_equality_halving"]
            print(
                f"  n={r['n']:2d} {r['partition']:15s} | R: pair={dp['reads_per_map']:6.1f} scr={si['reads_per_map']:6.1f} orb={ob['steady_reads_per_map']:5.1f} "
                f"| P: pair={dp['pulses_per_map']:7.1f} scr={si['pulses_per_map']:7.1f} orb={ob['steady_pulses_per_map']:7.1f} "
                f"| C_read*={r['breakeven_c_read_vs_both']} M*(C=50)={r['amortization_of_recorded_orbit_tax']['C_read_50']['M_star_to_repay_orbit_tax']}"
            )
    print("Part2 sample (M=100, episode_0 & mid_stream, all_42 & composed_wins_34):")
    for rec in p2["records"]:
        if rec["M"] == 100:
            rr = rec["results"]
            sh = rr["shared_convention_compass"]
            sg = rr["online_single_swap_gauge"]
            cg = rr["online_composed_gauge"]
            print(
                f"  M=100 {rec['flip_mode']:10s} {rec['support_subset']:16s} | "
                f"shared fail={sh['failure_rate']*100:5.1f}% comb/ep={sh['combined_per_episode']:.2f} | "
                f"single fail={sg['failure_rate']*100:4.2f}% comb/ep={sg['combined_per_episode']:.2f} | "
                f"composed fail={cg['failure_rate']*100:4.2f}% comb/ep={cg['combined_per_episode']:.2f} "
                f"(src -{rr['composed_source_reduction_pct_vs_single']}%)"
            )


if __name__ == "__main__":
    main()
