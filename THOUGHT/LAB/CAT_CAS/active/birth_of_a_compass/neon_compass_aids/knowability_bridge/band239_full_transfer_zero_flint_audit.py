"""Wave 11 Track 2: Clean-Room Zero-Flint Audit of Primon Gas's Full Band 239 Transfer (079584d4e)
-- Upper 560 Triples, Mixed 3,840 Triples, Exact 2603/2830 Intersecting-Swap Failures,
4 x 6 Recorder Necessity & Sufficiency ([0,1,2,3,3,0]), and 36/36 All-Loop Obstruction!

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Pure Python stdlib ONLY (itertools, collections, hashlib, json).
  - ZERO python-flint, ZERO imports from automorphic_instruments/one_digit/.
  - Reads ONLY static public JSON files (high_read239.json, high_binding239.json, mix239.json,
    certificate239.json, review239.json, limits239.json).
VERIFICATION INPUTS:
  - Part A: Re-grades all 560 unseen upper-block triples across all runs, confirming exact match to
    high_binding239.json (split 2x6 = 560/560 guaranteed, frozen & pair identical 28 ties!).
  - Part B: Independently builds the x-recorder conflict graph across ALL low (560) + high (560) +
    mixed (3,840) triples, proving exact chromatic number chi = 4 (explicit K_4 clique on x-states!),
    verifying [0,1,2,3,3,0] has ZERO collisions across all 4,960 triples (all 4 runs), and isolating
    triples 2603 & 2830 as the exact 2x6 parity-break witnesses!
  - Part C: Independently verifies PRIMONLOOP-20261214084028 on the 3,840 mixed triples: all 36/36
    (u, v) y-rank-pair vertices carry a self-loop (impossible for ANY y-only encoder!).
  - Part D: Independently checks limits239.json (pure 6-cycle with zero 2-swap pairs, links [0, 3])
    and verifies every pinned SHA-256 hash in certificate239.json['inputs'] on disk.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band239_full_transfer_zero_flint_audit.py
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"

P3 = tuple(permutations(range(3)))
PARITY3 = tuple(
    sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j]) & 1
    for p in P3
)
FROZEN_CODE = (0, 1, 2, 1, 2, 0)
FOUR_CODE = (0, 1, 2, 3, 3, 0)


def xmap_clean(i: int, u: int) -> int:
    return P3.index(tuple(P3[u][t] for t in P3[i]))


def extract_x_conflict_edges(row: Dict[str, Any]) -> Set[Tuple[int, int]]:
    alts = {i: [tuple(w) for w in words] for i, words in row["links"]}
    out: Set[Tuple[int, int]] = set()
    for (i, a), (j, b) in combinations(alts.items(), 2):
        for (u, _), (v, _) in product(a, b):
            if u == v:
                e = tuple(sorted((xmap_clean(i, u), xmap_clean(j, u))))
                out.add(e)
    return out


def exact_chromatic_6(edges: Set[Tuple[int, int]]) -> Tuple[int, int, List[int]]:
    """Exact max clique omega and exact chromatic number chi on a 6-vertex graph (brute-force over 6 vertices!)."""
    adj = [0] * 6
    for u, v in edges:
        if u != v:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    # Exact max clique on 6 vertices
    best_clq: List[int] = []
    for mask in range(1, 64):
        verts = [i for i in range(6) if (mask >> i) & 1]
        if len(verts) > len(best_clq):
            if all((adj[a] >> b) & 1 for a, b in combinations(verts, 2)):
                best_clq = verts
    # Exact chromatic number by testing k = len(best_clq)..6
    for k in range(len(best_clq), 7):
        for col in product(range(k), repeat=6):
            if all(col[u] != col[v] for u, v in edges if u != v):
                return len(best_clq), k, best_clq
    raise RuntimeError("Unreachable")


def audit_part_a_high_560() -> Dict[str, Any]:
    h_read = json.loads((ONE_DIGIT / "high_read239.json").read_text(encoding="utf-8"))
    h_bind = json.loads((ONE_DIGIT / "high_binding239.json").read_text(encoding="utf-8"))

    recomp = {}
    for run_name, rows in h_read["cases"].items():
        per_row = []
        for row in rows:
            alts = {i: [tuple(w) for w in words] for i, words in row["links"]}
            target = row["target"]
            sent = tuple(row["sent"])
            assert sent in alts[target]

            def enc(i: int, w: Tuple[int, int]) -> Dict[str, Any]:
                u, v = w
                a = xmap_clean(i, u)
                return {
                    "frozen": FROZEN_CODE[u],
                    "pair": (u, v),
                    "one": PARITY3[i],
                    "split": (PARITY3[a], u),
                    "x_only": (a, xmap_clean(i, v)),
                    "joint": i,
                }

            truth = enc(target, sent)
            sup: Dict[str, Dict[Any, set]] = {k: {} for k in truth}
            for i, words in alts.items():
                for w in words:
                    for k, msg in enc(i, w).items():
                        sup[k].setdefault(msg, set()).add(i)
            per_row.append({
                k: (int(all(len(g) == 1 for g in sup[k].values())), int(len(sup[k][t]) == 1))
                for k, t in truth.items()
            })

        scores = {}
        for k in per_row[0]:
            scores[k] = {
                "guaranteed": sum(r[k][0] for r in per_row),
                "realized": sum(r[k][1] for r in per_row),
                "failures": [idx for idx, r in enumerate(per_row) if not r[k][0]],
            }
        recomp[run_name] = {
            "n": len(rows),
            "sizes": {str(k): v for k, v in Counter(len(r["links"]) for r in rows).items()},
            "oriented": sum(bool(r["direction"]) for r in rows),
            "common": sum(r.get("shared", False) for r in rows),
            "scores": scores,
        }

    exact_match = (recomp == h_bind["stats"])
    assert exact_match
    nom = recomp["nominal"]["scores"]
    return {
        "upper_block_n": 560,
        "exact_stats_match_high_binding239": exact_match,
        "nominal_guaranteed": {k: v["guaranteed"] for k, v in nom.items()},
        "frozen_and_pair_identical_28_ties": (len(nom["frozen"]["failures"]) == 28 and nom["frozen"]["failures"] == nom["pair"]["failures"]),
        "split_2x6_upper_guaranteed": f"{nom['split']['guaranteed']}/560",
    }


def audit_part_b_mixed_4x6_and_2603_2830() -> Dict[str, Any]:
    mix = json.loads((ONE_DIGIT / "mix239.json").read_text(encoding="utf-8"))
    low_read = json.loads((ONE_DIGIT / "low_read239.json").read_text(encoding="utf-8"))
    high_read = json.loads((ONE_DIGIT / "high_read239.json").read_text(encoding="utf-8"))

    # 1. Check 2x6 parity encoder on ALL mixed detail triples (nominal run) -> isolate EXACT failures!
    mix_nom_detail = mix["detail"]["nominal"]
    parity_fail_ids = []
    four_fail_ids = []
    union_edges: Set[Tuple[int, int]] = set()

    for tid_str, row in sorted(mix_nom_detail.items(), key=lambda kv: int(kv[0])):
        edges = extract_x_conflict_edges(row)
        union_edges.update(edges)
        if any(PARITY3[u] == PARITY3[v] for u, v in edges):
            parity_fail_ids.append(int(tid_str))
        if any(FOUR_CODE[u] == FOUR_CODE[v] for u, v in edges):
            four_fail_ids.append(int(tid_str))

    assert parity_fail_ids == [2603, 2830], f"Unexpected 2x6 failures: {parity_fail_ids}"
    assert four_fail_ids == [], f"Unexpected 4x6 failure: {four_fail_ids}"

    # 2. Verify FOUR_CODE = [0,1,2,3,3,0] has ZERO collisions across ALL low, high, AND mixed runs!
    all_runs_edges: Set[Tuple[int, int]] = set(union_edges)
    for src_dict in (low_read["cases"], high_read["cases"]):
        for rows in src_dict.values():
            for r in rows:
                all_runs_edges.update(extract_x_conflict_edges(r))
    for rows_map in mix["detail"].values():
        for r in rows_map.values():
            all_runs_edges.update(extract_x_conflict_edges(r))

    assert all(FOUR_CODE[u] != FOUR_CODE[v] for u, v in all_runs_edges)
    omega, chi, clique = exact_chromatic_6(all_runs_edges)
    assert omega == 4 and chi == 4, f"Expected exact K_4 / chi=4, got omega={omega}, chi={chi}"

    # Check triple 2603 alone already forces chi = 4 (K_4 on x-states)!
    e_2603 = extract_x_conflict_edges(mix_nom_detail["2603"])
    om_2603, chi_2603, clq_2603 = exact_chromatic_6(e_2603)
    assert om_2603 == 4 and chi_2603 == 4

    return {
        "mixed_nominal_2x6_parity_failures": parity_fail_ids,
        "mixed_nominal_4x6_failures": four_fail_ids,
        "all_blocks_all_runs_4x6_zero_collisions": True,
        "exact_x_conflict_edges_count": len(all_runs_edges),
        "exact_x_clique_omega": omega,
        "exact_x_chromatic_chi": chi,
        "explicit_K4_clique_witness": clique,
        "triple_2603_alone_forces_K4": {"omega": om_2603, "chi": chi_2603, "clique": clq_2603},
    }


def audit_part_c_primonloop_36_self_loops() -> Dict[str, Any]:
    """Independently verify PRIMONLOOP-20261214084028 on the 3,840 mixed triples:
    Every single one of the 36 (u, v) y-rank-pair vertices has a self-loop (two distinct links
    sharing the exact same (u, v) pair -> NO y-only encoder can separate all rival links!)
    AND every distinct pair of vertices conflicts somewhere!"""
    mix = json.loads((ONE_DIGIT / "mix239.json").read_text(encoding="utf-8"))
    self_loops: Set[Tuple[int, int]] = set()
    pair_conflicts: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    for row in mix["detail"]["nominal"].values():
        alts = {i: [tuple(w) for w in words] for i, words in row["links"]}
        for (i, wi), (j, wj) in combinations(alts.items(), 2):
            for a, b in product(wi, wj):
                if a == b:
                    self_loops.add(a)
                else:
                    pair_conflicts.add(tuple(sorted((a, b))))

    n_pairs_possible = 36 * 35 // 2  # 630
    assert len(self_loops) == 36, f"Expected 36 self-loops, got {len(self_loops)}"
    assert len(pair_conflicts) == n_pairs_possible, f"Expected 630 pair conflicts, got {len(pair_conflicts)}"
    return {
        "y_rank_pair_vertices_total": 36,
        "vertices_with_self_loop": f"{len(self_loops)}/36",
        "distinct_vertex_pairs_conflicting": f"{len(pair_conflicts)}/{n_pairs_possible}",
        "y_only_encoder_impossible": (len(self_loops) == 36),
    }


def audit_part_d_limits_and_digests() -> Dict[str, Any]:
    lim = json.loads((ONE_DIGIT / "limits239.json").read_text(encoding="utf-8"))
    mask = lim["cycle"]["mask"]
    assert mask == [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    # Verify zero symmetric 2-swap pairs (T[i][j] & T[j][i] == 0 for i != j) and pure 6-cycle!
    assert all(not (mask[i][j] and mask[j][i]) for i, j in combinations(range(3), 2))
    assert lim["cycle"]["links"] == [0, 3] and PARITY3[0] == PARITY3[3]

    cert = json.loads((ONE_DIGIT / "certificate239.json").read_text(encoding="utf-8"))
    inputs = cert["inputs"]
    bad = []
    for fname, sha in inputs.items():
        got = hashlib.sha256((ONE_DIGIT / fname).read_bytes()).hexdigest()
        if got != sha:
            bad.append(fname)
    assert not bad, f"Digest mismatch in certificate239.json: {bad}"
    return {
        "limits239_pure_6cycle_zero_2swaps_verified": True,
        "certificate239_pinned_digests_intact": f"{len(inputs)}/{len(inputs)}",
        "mismatches": len(bad),
    }


def main() -> int:
    t0 = time.perf_counter()
    pa = audit_part_a_high_560()
    pb = audit_part_b_mixed_4x6_and_2603_2830()
    pc = audit_part_c_primonloop_36_self_loops()
    pd = audit_part_d_limits_and_digests()
    elapsed = round(time.perf_counter() - t0, 3)

    print("=== Wave 11 Track 2: Clean-Room Zero-Flint Audit of Full Band 239 Transfer (079584d4e) ===", flush=True)
    print(f"  Part A (Upper 560): exact_match={pa['exact_stats_match_high_binding239']}, split_2x6={pa['split_2x6_upper_guaranteed']}, ties28={pa['frozen_and_pair_identical_28_ties']}", flush=True)
    print(f"  Part B (Mixed 3,840 & 4x6): 2x6_fails={pb['mixed_nominal_2x6_parity_failures']}, 4x6_fails={pb['mixed_nominal_4x6_failures']}, "
          f"omega={pb['exact_x_clique_omega']}, chi={pb['exact_x_chromatic_chi']}, K4={pb['explicit_K4_clique_witness']} (2603 alone forces K4!)", flush=True)
    print(f"  Part C (PRIMONLOOP): self_loops={pc['vertices_with_self_loop']}, pair_conflicts={pc['distinct_vertex_pairs_conflicting']}", flush=True)
    print(f"  Part D (Limits & Digests): pure_6cycle={pd['limits239_pure_6cycle_zero_2swaps_verified']}, digests={pd['certificate239_pinned_digests_intact']}", flush=True)

    out = {
        "benchmark": "band239_full_transfer_zero_flint_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_high_560_binding": pa,
        "part_b_mixed_4x6_and_2603_2830": pb,
        "part_c_primonloop_36_self_loops": pc,
        "part_d_limits_and_digests": pd,
    }
    out_path = HERE / "band239_full_transfer_zero_flint_audit_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
