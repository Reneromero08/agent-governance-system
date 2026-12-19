#!/usr/bin/env python3
"""Exact algebraic analysis of L_w, R_w, and P_w = R_w o L_w on S_5 x {0,1}^w.

MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

HARNESS_DIR = Path(
    str(Path(__file__).resolve().parents[2] / 'moonshot_core')
)
sys.path.insert(0, str(HARNESS_DIR))
import core_wall2_harness as H  # type: ignore

S5 = H.S5


def build_sweep_perms(w: int) -> Tuple[List[int], List[int], List[int]]:
    """Build exact permutation arrays for L_w, R_w, and P_w = R_w o L_w on S_5 x {0,1}^w.
    State index = (q << w) | tape_mask, where bit c of tape_mask is tape[c].
    """
    n_tape = 1 << w
    N = 120 * n_tape
    L_map = [0] * N
    R_map = [0] * N

    step_lr = S5.step_lr
    step_rl = S5.step_rl

    for q0 in range(120):
        base = q0 << w
        for mask in range(n_tape):
            # L_w: c = 0 .. w-1
            q = q0
            out_mask = 0
            for c in range(w):
                bit = (mask >> c) & 1
                q, ob = step_lr(q, bit)
                if ob:
                    out_mask |= 1 << c
            L_map[base | mask] = (q << w) | out_mask

            # R_w: c = w-1 .. 0
            q = q0
            out_mask = 0
            for c in range(w - 1, -1, -1):
                bit = (mask >> c) & 1
                q, ob = step_rl(q, bit)
                if ob:
                    out_mask |= 1 << c
            R_map[base | mask] = (q << w) | out_mask

    P_map = [R_map[L_map[i]] for i in range(N)]
    return L_map, R_map, P_map


def cycle_stats(perm: List[int]) -> Dict[str, object]:
    N = len(perm)
    img_size = len(set(perm))
    bijective = img_size == N
    if not bijective:
        return {"N": N, "bijective": False, "image_size": img_size}

    visited = bytearray(N)
    lengths: List[int] = []
    for i in range(N):
        if not visited[i]:
            cur = i
            clen = 0
            while not visited[cur]:
                visited[cur] = 1
                cur = perm[cur]
                clen += 1
            lengths.append(clen)

    lengths.sort(reverse=True)
    order = 1
    for l in lengths:
        order = math.lcm(order, l)
    parity = sum(l - 1 for l in lengths) % 2  # 0 = even (A_N), 1 = odd
    h_n = sum(1.0 / k for k in range(1, N + 1))
    return {
        "N": N,
        "bijective": True,
        "num_cycles": len(lengths),
        "expected_rand_cycles": round(h_n, 2),
        "max_cycle": lengths[0],
        "max_cycle_frac": round(lengths[0] / N, 6),
        "min_cycle": lengths[-1],
        "top_5_cycles": lengths[:5],
        "fixed_points": sum(1 for l in lengths if l == 1),
        "parity": "even" if parity == 0 else "odd",
        "log10_order": round(math.log10(order), 3) if order > 1 else 0.0,
        "order_digits": len(str(order)),
    }


def check_transitivity_and_primitivity(L_map: List[int], R_map: List[int]) -> Dict[str, object]:
    """Check if <L_w, R_w> is transitive and primitive (no nontrivial invariant quotients)."""
    N = len(L_map)
    # 1. Transitivity via BFS from 0
    seen = bytearray(N)
    seen[0] = 1
    stack = [0]
    count = 1
    while stack:
        u = stack.pop()
        for v in (L_map[u], R_map[u]):
            if not seen[v]:
                seen[v] = 1
                count += 1
                stack.append(v)
    transitive = count == N

    if not transitive:
        return {"transitive": False, "orbit_of_0": count, "primitive": False}

    # 2. Primitivity (Atkinson's algorithm / union-find congruence closure):
    # A transitive group G is primitive iff for every y != 0, the smallest G-congruence
    # merging 0 ~ y is the universal relation (1 block).
    # We test all y in 1..N-1. If any y gives >1 block, we found a nontrivial quotient!
    parent = list(range(N))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def test_pair(y: int) -> int:
        for i in range(N):
            parent[i] = i
        blocks = N
        parent[y] = 0
        blocks -= 1
        queue = [(0, y)]
        while queue and blocks > 1:
            a, b = queue.pop()
            for f in (L_map, R_map):
                ra = find(f[a])
                rb = find(f[b])
                if ra != rb:
                    if ra < rb:
                        parent[rb] = ra
                    else:
                        parent[ra] = rb
                    blocks -= 1
                    queue.append((ra, rb))
        return blocks

    nontrivial_quotient = None
    for y in range(1, N):
        b = test_pair(y)
        if b > 1:
            nontrivial_quotient = {"merged_with_0": y, "num_blocks": b, "block_size": N // b}
            break

    return {
        "transitive": True,
        "primitive": nontrivial_quotient is None,
        "nontrivial_quotient": nontrivial_quotient,
    }


def anf_degrees_and_mixing(w: int, t_max: int) -> List[Dict[str, object]]:
    """Starting from q = id_elem and all 2^w initial tapes, track after r = 1..t_max sweeps:
    - distinct output tapes, distinct (q, tape), distinct q (out of 120)
    - Shannon entropy of q distribution (max log2(120) = 6.9069 bits)
    - F_2 ANF max degree and average degree of output tape bits and q-index bits
    - F_2 linear rank of output tape bit truth tables over {0,1}^w
    """
    n_tape = 1 << w
    # Maintain current (q, tape_mask) for each init_mask in 0..2^w - 1
    qs = [S5.id_elem] * n_tape
    tapes = list(range(n_tape))
    step_lr = S5.step_lr
    step_rl = S5.step_rl

    def mobius_anf_deg(truth_table: List[int]) -> int:
        a = truth_table[:]
        for b in range(w):
            step = 1 << b
            for m in range(n_tape):
                if m & step:
                    a[m] ^= a[m ^ step]
        max_d = 0
        for m, v in enumerate(a):
            if v:
                d = m.bit_count()
                if d > max_d:
                    max_d = d
        return max_d

    rows = []
    for r in range(1, t_max + 1):
        is_lr = (r - 1) % 2 == 0
        for idx in range(n_tape):
            q = qs[idx]
            mask = tapes[idx]
            out_mask = 0
            if is_lr:
                for c in range(w):
                    bit = (mask >> c) & 1
                    q, ob = step_lr(q, bit)
                    if ob:
                        out_mask |= 1 << c
            else:
                for c in range(w - 1, -1, -1):
                    bit = (mask >> c) & 1
                    q, ob = step_rl(q, bit)
                    if ob:
                        out_mask |= 1 << c
            qs[idx] = q
            tapes[idx] = out_mask

        q_counts = Counter(qs)
        q_ent = -sum((cnt / n_tape) * math.log2(cnt / n_tape) for cnt in q_counts.values())
        tape_degs = [mobius_anf_deg([(tapes[i] >> c) & 1 for i in range(n_tape)]) for c in range(w)]
        q_degs = [mobius_anf_deg([(qs[i] >> b) & 1 for i in range(n_tape)]) for b in range(7)]
        rows.append(
            {
                "sweep_r": r,
                "dir": "L->R" if is_lr else "R->L",
                "distinct_q": len(q_counts),
                "q_entropy_bits": round(q_ent, 4),
                "max_q_entropy": round(min(w, math.log2(120)), 4),
                "distinct_tapes": len(set(tapes)),
                "distinct_pairs": len(set(zip(qs, tapes))),
                "tape_anf_degs": tape_degs,
                "q_anf_degs": q_degs,
            }
        )
    return rows


def check_s5_single_cell_and_coupled_bijectivity() -> Dict[str, object]:
    lr_img = {S5.step_lr(q, b) for q in range(120) for b in (0, 1)}
    rl_img = {S5.step_rl(q, b) for q in range(120) for b in (0, 1)}
    # Check subgroup generated by gL0, gL1 and gR0, gR1 in S_5
    def gen_subgroup(gens: List[int]) -> int:
        seen = {S5.id_elem}
        stack = [S5.id_elem]
        while stack:
            u = stack.pop()
            for g in gens:
                v = S5.mul[u][g]
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen)

    return {
        "step_lr_image": len(lr_img),
        "step_rl_image": len(rl_img),
        "subgroup_L_size": gen_subgroup([S5.gL0, S5.gL1]),
        "subgroup_R_size": gen_subgroup([S5.gR0, S5.gR1]),
        "nlL_weight": sum(S5.nlL),
        "nlR_weight": sum(S5.nlR),
    }


def main() -> None:
    t0 = time.time()
    out: Dict[str, object] = {}
    out["single_cell"] = check_s5_single_cell_and_coupled_bijectivity()
    print("=== Single-cell S_5 properties ===")
    print(json.dumps(out["single_cell"], indent=2))

    out["widths"] = {}
    for w in (3, 4, 5, 6):
        tw0 = time.time()
        L_map, R_map, P_map = build_sweep_perms(w)
        res = {
            "L_w": cycle_stats(L_map),
            "R_w": cycle_stats(R_map),
            "P_w": cycle_stats(P_map),
            "group_action": check_transitivity_and_primitivity(L_map, R_map),
            "mixing_from_id": anf_degrees_and_mixing(w, max(6, w)),
            "elapsed_s": round(time.time() - tw0, 3),
        }
        out["widths"][str(w)] = res
        print(f"\n=== w = {w} (N = {len(L_map)}, elapsed {res['elapsed_s']}s) ===")
        print("L_w:", res["L_w"])
        print("R_w:", res["R_w"])
        print("P_w = R_w o L_w:", res["P_w"])
        print("<L_w, R_w> action:", res["group_action"])
        for row in res["mixing_from_id"]:
            print(
                f"  r={row['sweep_r']} ({row['dir']}): dist_q={row['distinct_q']}, "
                f"H(q)={row['q_entropy_bits']}/{row['max_q_entropy']}, "
                f"dist_tapes={row['distinct_tapes']}/{1<<w}, "
                f"tape_deg={row['tape_anf_degs']}, q_deg={row['q_anf_degs']}"
            )

    out_path = Path(str(Path(__file__).resolve().parent / "s5_algebra_results.json"))
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved to {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
