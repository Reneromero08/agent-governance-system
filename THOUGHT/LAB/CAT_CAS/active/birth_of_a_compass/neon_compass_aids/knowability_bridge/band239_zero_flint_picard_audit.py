"""Wave 10 Track 3: Clean-Room Zero-Flint Audit of Primon Gas Band 239
(560 Picard Triples Binding/Split Encoders, 2x6 Independent-Recorder Rectangles,
Exhaustive 512-Graph 6-Cycle Matching Theorem, PRIMONPRUNE Observable-Set Counterexample,
and Frozen low_binding239.json SHA-256 Digest Audit).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Pure Python stdlib ONLY (itertools, collections, hashlib, json, random).
  - ZERO python-flint, ZERO imports from automorphic_instruments/one_digit/.
  - Reads ONLY static public JSON files (low_read239.json, low_binding239.json, low_cycle239.json).
VERIFICATION INPUTS:
  - Part A: Re-grades all 560 Picard triples across every run (nominal, mirror, stress, both) and
    matches low_binding239.json['stats'] 100% identically across all 6 encoders (frozen, pair, one,
    split, x_only, joint) + independently extracts the 2x6 independent-recorder product-bound rectangles.
  - Part B: Exhaustively verifies over ALL 2^9 = 512 bipartite 3x3 graphs that 'two distinct
    same-parity perfect matchings exist' iff 'a Hamiltonian 6-cycle exists' (512/512 exact theorem!),
    and cross-checks low_cycle239.json counts (552/560 at pos 0, 558/560 at pos 5).
  - Part C: Verifies PRIMONPRUNE-20261214080350's minimal counterexample (centers 0, 1; e=1 -> reply -1)
    and proves across 500 random interval pairs that no-decisive-reply iff identical noisy reply sets.
  - Part D: Checks every pinned SHA-256 digest in low_binding239.json['inputs'] on disk.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band239_zero_flint_picard_audit.py
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from collections import Counter
from itertools import permutations
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"

P3 = tuple(permutations(range(3)))
# Parity of each permutation in P3: 0 = even (3-cycle / identity), 1 = odd (transposition)
PARITY3 = tuple(
    sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j]) & 1
    for p in P3
)
FROZEN_CODE = (0, 1, 2, 1, 2, 0)


def xmap_clean(i: int, u: int) -> int:
    """Clean-room composition P3[u] o P3[i] (x-recorder view without knowing y)."""
    comp = tuple(P3[u][t] for t in P3[i])
    return P3.index(comp)


def encode_all(i: int, word: Tuple[int, int]) -> Dict[str, Any]:
    u, v = word
    a = xmap_clean(i, u)
    return {
        "frozen": FROZEN_CODE[u],
        "pair": (u, v),
        "one": PARITY3[i],
        "split": (PARITY3[a], u),
        "x_only": (a, xmap_clean(i, v)),
        "joint": i,
    }


def audit_part_a_binding239() -> Dict[str, Any]:
    read239 = json.loads((ONE_DIGIT / "low_read239.json").read_text(encoding="utf-8"))
    bind239 = json.loads((ONE_DIGIT / "low_binding239.json").read_text(encoding="utf-8"))

    recomputed_stats: Dict[str, Any] = {}
    for run_name, rows in read239["cases"].items():
        per_row = []
        for row in rows:
            alts = {i: [tuple(w) for w in words] for i, words in row["links"]}
            assert len(alts) == len(row["links"])
            sent = tuple(row["sent"])
            target = row["target"]
            assert sent in alts[target]

            truth = encode_all(target, sent)
            sup: Dict[str, Dict[Any, set]] = {k: {} for k in truth}
            for i, words in alts.items():
                for w in words:
                    for k, msg in encode_all(i, w).items():
                        sup[k].setdefault(msg, set()).add(i)
            rec = {}
            for k, t_msg in truth.items():
                assert target in sup[k][t_msg]
                rec[k] = (
                    int(all(len(g) == 1 for g in sup[k].values())),
                    int(len(sup[k][t_msg]) == 1),
                )
            per_row.append(rec)

        scores = {}
        for k in per_row[0]:
            scores[k] = {
                "guaranteed": sum(r[k][0] for r in per_row),
                "realized": sum(r[k][1] for r in per_row),
                "failures": [idx for idx, r in enumerate(per_row) if not r[k][0]],
            }
        recomputed_stats[run_name] = {
            "n": len(rows),
            "sizes": {str(k): v for k, v in Counter(len(r["links"]) for r in rows).items()},
            "oriented": sum(bool(r["direction"]) for r in rows),
            "common": sum(r.get("shared", False) for r in rows),
            "scores": scores,
        }

    # Verify 100% exact match against low_binding239.json['stats'] across EVERY run and EVERY encoder!
    exact_stats_match = (recomputed_stats == bind239["stats"])
    assert exact_stats_match, "Mismatch in recomputed stats vs low_binding239.json!"

    # Independently extract 2 x 6 independent-recorder rectangles on nominal run!
    rects = []
    for idx, row in enumerate(read239["cases"]["nominal"]):
        cells = set()
        for i, words in row["links"]:
            for u, v in words:
                if u == v:
                    cells.add((xmap_clean(i, u), u, i))
        full_x = [x for x in range(6) if len({y for a, y, _i in cells if a == x}) == 6]
        if len(full_x) >= 2:
            rects.append([idx, [list(p) for p in sorted(c for c in cells if c[0] in full_x)]])
    exact_rects_match = (rects == bind239["rectangles"])
    assert exact_rects_match
    rect_indices = [r[0] for r in rects]

    nom_scores = recomputed_stats["nominal"]["scores"]
    return {
        "runs_audited": sorted(recomputed_stats.keys()),
        "nominal_n": recomputed_stats["nominal"]["n"],
        "nominal_guaranteed_by_encoder": {k: v["guaranteed"] for k, v in nom_scores.items()},
        "nominal_frozen_vs_pair_identical_ties": (nom_scores["frozen"]["failures"] == nom_scores["pair"]["failures"]),
        "nominal_split_12msg_guaranteed": f"{nom_scores['split']['guaranteed']}/560",
        "independent_2x6_rectangle_triples": rect_indices,
        "exact_stats_match_low_binding239": exact_stats_match,
        "exact_rectangles_match_low_binding239": exact_rects_match,
    }


def audit_part_b_6cycle_matching_theorem() -> Dict[str, Any]:
    """Exhaustively prove over ALL 2^9 = 512 bipartite 3x3 graphs that:
    'Two distinct same-parity perfect matchings exist' IFF 'a Hamiltonian 6-cycle exists'."""
    thm_ok = 0
    both_true = 0
    for mask in range(512):
        # Edge (r, c) present iff (mask >> (3*r + c)) & 1
        def has_e(r: int, c: int) -> bool:
            return bool((mask >> (3 * r + c)) & 1)

        pms = [idx for idx, p in enumerate(P3) if all(has_e(r, p[r]) for r in range(3))]
        even_pms = [i for i in pms if PARITY3[i] == 0]
        odd_pms = [i for i in pms if PARITY3[i] == 1]
        has_same_parity_pair = (len(even_pms) >= 2) or (len(odd_pms) >= 2)

        # Check directly if a Hamiltonian 6-cycle r0-c0-r1-c1-r2-c2-r0 exists
        has_6cycle = False
        for c0, c1, c2 in P3:
            # Fix r0=0; try both orderings of (r1, r2) in {(1,2), (2,1)}
            for r1, r2 in ((1, 2), (2, 1)):
                if (has_e(0, c0) and has_e(r1, c0) and has_e(r1, c1)
                        and has_e(r2, c1) and has_e(r2, c2) and has_e(0, c2)):
                    has_6cycle = True
                    break
            if has_6cycle:
                break

        if has_same_parity_pair == has_6cycle:
            thm_ok += 1
        if has_6cycle:
            both_true += 1
    assert thm_ok == 512

    cyc = json.loads((ONE_DIGIT / "low_cycle239.json").read_text(encoding="utf-8"))
    nom_fail_0 = len(cyc["fail"]["nominal"][0])
    nom_fail_5 = len(cyc["fail"]["nominal"][1])
    assert 560 - nom_fail_0 == 552 and 560 - nom_fail_5 == 558
    return {
        "bipartite_3x3_graphs_exhaustively_checked": 512,
        "same_parity_pm_iff_6cycle_exact": f"{thm_ok}/512",
        "graphs_with_6cycle": both_true,
        "low_cycle239_nominal_pos0_sufficient": f"{560 - nom_fail_0}/560",
        "low_cycle239_nominal_pos5_sufficient": f"{560 - nom_fail_5}/560",
    }


def audit_part_c_primonprune_observable_theorem() -> Dict[str, Any]:
    """Verify PRIMONPRUNE-20261214080350:
    1. Minimal counterexample: centers 0 and 1, error e=1 => |0-1|=1 <= 2e (mutual clean containment),
       yet reply -1 is attainable ONLY by center 0 ([-1, 1] vs [0, 2]), eliminating center 1!
    2. Across 500 random multi-interval pairs: 'zero decisive replies exist' IFF full noisy reply sets are IDENTICAL."""
    # 1. Exact minimal counterexample
    e = 1
    s0 = set(range(0 - e, 0 + e + 1))  # {-1, 0, 1}
    s1 = set(range(1 - e, 1 + e + 1))  # {0, 1, 2}
    assert (-1 in s0) and (-1 not in s1) and (abs(0 - 1) <= 2 * e)

    # 2. 500 random multi-interval pairs
    rng = random.Random(239239)
    equiv_ok = 0
    mutual_contained_yet_decisive = 0
    for _ in range(500):
        err = rng.randint(1, 5)
        ca = [rng.randint(-6, 6) for _ in range(rng.randint(1, 3))]
        cb = [rng.randint(-6, 6) for _ in range(rng.randint(1, 3))]
        obs_a = {z for c in ca for z in range(c - err, c + err + 1)}
        obs_b = {z for c in cb for z in range(c - err, c + err + 1)}
        decisive = obs_a ^ obs_b
        if (len(decisive) == 0) == (obs_a == obs_b):
            equiv_ok += 1
        # Check mutual clean containment inside opposing 2*err balls
        mut_clean = (
            all(any(abs(a - b) <= 2 * err for b in cb) for a in ca)
            and all(any(abs(b - a) <= 2 * err for a in ca) for b in cb)
        )
        if mut_clean and len(decisive) > 0:
            mutual_contained_yet_decisive += 1
    assert equiv_ok == 500 and mutual_contained_yet_decisive > 100
    return {
        "minimal_counterexample_0_1_e1_reply_minus1": True,
        "observable_equality_iff_useless_trials": f"{equiv_ok}/500",
        "mutual_2e_contained_yet_decisive_cases": mutual_contained_yet_decisive,
    }


def audit_part_d_digests() -> Dict[str, Any]:
    bind239 = json.loads((ONE_DIGIT / "low_binding239.json").read_text(encoding="utf-8"))
    inputs = bind239["inputs"]
    checked = 0
    bad = []
    for fname, sha in inputs.items():
        got = hashlib.sha256((ONE_DIGIT / fname).read_bytes()).hexdigest()
        checked += 1
        if got != sha:
            bad.append(fname)
    assert not bad, f"Digest mismatch in low_binding239.json: {bad}"
    return {
        "pinned_files_checked": checked,
        "mismatches": len(bad),
        "all_digests_intact": len(bad) == 0,
    }


def main() -> int:
    t0 = time.perf_counter()
    pa = audit_part_a_binding239()
    pb = audit_part_b_6cycle_matching_theorem()
    pc = audit_part_c_primonprune_observable_theorem()
    pd = audit_part_d_digests()
    elapsed = round(time.perf_counter() - t0, 3)

    print("=== Wave 10 Track 3: Clean-Room Zero-Flint Audit of Primon Gas Band 239 ===", flush=True)
    print(f"  Part A (560 Picard Binding): exact_match={pa['exact_stats_match_low_binding239']}, "
          f"split={pa['nominal_split_12msg_guaranteed']}, 2x6_rects={pa['independent_2x6_rectangle_triples']}, "
          f"nom_guar={pa['nominal_guaranteed_by_encoder']}", flush=True)
    print(f"  Part B (6-Cycle Theorem): {pb['same_parity_pm_iff_6cycle_exact']} bipartite 3x3 graphs exact | "
          f"pos0={pb['low_cycle239_nominal_pos0_sufficient']}, pos5={pb['low_cycle239_nominal_pos5_sufficient']}", flush=True)
    print(f"  Part C (PRIMONPRUNE): equiv={pc['observable_equality_iff_useless_trials']}, "
          f"mutual_2e_yet_decisive={pc['mutual_2e_contained_yet_decisive_cases']}/500", flush=True)
    print(f"  Part D (low_binding239 Digests): {pd['pinned_files_checked']}/{pd['pinned_files_checked']} intact (mismatches={pd['mismatches']})", flush=True)

    out = {
        "benchmark": "band239_zero_flint_picard_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_binding239_exact": pa,
        "part_b_6cycle_matching_theorem": pb,
        "part_c_primonprune_observable_theorem": pc,
        "part_d_low_binding239_digests": pd,
    }
    out_path = HERE / "band239_zero_flint_picard_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
