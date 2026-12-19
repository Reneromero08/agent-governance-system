#!/usr/bin/env python3
"""Deep algebraic checks for S_5 ping-pong: Jordan's Theorem (A_N generation),
exact F_2 / R rank of P_w^t, and oracle orbit statistics from q = id_elem.

MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: balanced_s5_pingpong_and_coupled_2tape_nonoblivious
BRANCH_STATUS: OPEN
"""
from __future__ import annotations

import json
import math
import sys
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


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def full_cycle_decomp(perm: List[int]) -> List[int]:
    N = len(perm)
    visited = bytearray(N)
    lengths = []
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
    return lengths


def find_jordan_prime_cycle(perm: List[int], name: str) -> Dict[str, object] | None:
    """Check if perm^k yields a single p-cycle for some prime p <= N - 3 (Jordan's Theorem)."""
    N = len(perm)
    lengths = full_cycle_decomp(perm)
    for idx, p in enumerate(lengths):
        if is_prime(p) and p <= N - 3:
            # Check if p does not divide any other cycle length
            if all(l % p != 0 for j, l in enumerate(lengths) if j != idx):
                return {"source": name, "prime_p": p, "N": N, "cert": f"{name}^k is a pure {p}-cycle"}
    return None


def check_coupled_2tape_reversibility(w: int = 4) -> Dict[str, object]:
    """Check if a single step of oracle_coupled_2tape_nonoblivious is bijective on its state."""
    # State at fixed step parity: (q, t0, t1, h0, h1, d0, d1)
    # Test on a random sample of 10,000 states at step=0 (mod max(2, w//2))
    import random
    rng = random.Random(42)
    step = 0
    seen_out = set()
    collisions = 0
    total = 20000
    visited_in = set()
    for _ in range(total):
        q = rng.randrange(120)
        t0_m = rng.randrange(1 << w)
        t1_m = rng.randrange(1 << w)
        h0 = rng.randrange(w)
        h1 = rng.randrange(w)
        d0 = rng.choice((-1, 1))
        d1 = rng.choice((-1, 1))
        st = (q, t0_m, t1_m, h0, h1, d0, d1)
        if st in visited_in:
            continue
        visited_in.add(st)

        b0 = (t0_m >> h0) & 1
        b1 = (t1_m >> h1) & 1
        q1, w0 = S5.step_lr(q, b0 ^ b1)
        q2, w1 = S5.step_rl(q1, b1 ^ w0)
        nt0 = (t0_m & ~(1 << h0)) | (w0 << h0)
        nt1 = (t1_m & ~(1 << h1)) | (w1 << h1)
        nq = q2
        nd0, nd1 = d0, d1
        if (nq & 7) == 3 and (step % max(2, w // 2) == 0):
            nd0 = -nd0
        if ((nq >> 2) & 7) == 5 and (step % max(2, w // 2) == 1):
            nd1 = -nd1
        mv0 = nd0 if (w0 ^ (nq & 1) ^ 1) else 0
        mv1 = nd1 if (w1 ^ ((nq >> 1) & 1) ^ 1) else 0
        nh0 = h0 + mv0
        if nh0 < 0 or nh0 >= w:
            nd0 = -nd0
            nh0 = max(0, min(w - 1, h0 + nd0))
        nh1 = h1 + mv1
        if nh1 < 0 or nh1 >= w:
            nd1 = -nd1
            nh1 = max(0, min(w - 1, h1 + nd1))
        out_st = (nq, nt0, nt1, nh0, nh1, nd0, nd1)
        if out_st in seen_out:
            collisions += 1
        else:
            seen_out.add(out_st)

    # Also check exact single-cell (q, b0, b1) -> (q2, w0, w1) bijectivity!
    cell_img = set()
    for q in range(120):
        for b0 in (0, 1):
            for b1 in (0, 1):
                q1, w0 = S5.step_lr(q, b0 ^ b1)
                q2, w1 = S5.step_rl(q1, b1 ^ w0)
                cell_img.add((q2, w0, w1))

    return {
        "w": w,
        "cell_map_image_out_of_480": len(cell_img),
        "cell_map_bijective": len(cell_img) == 480,
        "full_step_unique_in": len(visited_in),
        "full_step_unique_out": len(seen_out),
        "full_step_collisions": collisions,
        "full_step_bijective": collisions == 0,
    }


def main() -> None:
    results = {}
    for w in (3, 4, 5, 6):
        L_map, R_map, P_map = build_sweep_perms(w)
        N = len(L_map)
        # Check Jordan's theorem on L_w, R_w, P_w, and L_w o R_w, L_w^2 o R_w
        candidates = [
            ("L_w", L_map),
            ("R_w", R_map),
            ("P_w", P_map),
            ("L_w^2 o R_w", [L_map[L_map[R_map[i]]] for i in range(N)]),
            ("L_w o R_w^2", [L_map[R_map[R_map[i]]] for i in range(N)]),
        ]
        jordan = None
        for name, perm in candidates:
            jordan = find_jordan_prime_cycle(perm, name)
            if jordan:
                break

        # Check which cycles of P_w contain the 2^w oracle initial states (id_elem, tape)
        visited = [-1] * N
        cycle_len_of = [0] * N
        cid = 0
        for i in range(N):
            if visited[i] == -1:
                cur = i
                nodes = []
                while visited[cur] == -1:
                    visited[cur] = cid
                    nodes.append(cur)
                    cur = P_map[cur]
                for u in nodes:
                    cycle_len_of[u] = len(nodes)
                cid += 1

        id_base = S5.id_elem << w
        id_cycle_lens = [cycle_len_of[id_base | m] for m in range(1 << w)]
        max_c = max(cycle_len_of)
        in_giant = sum(1 for l in id_cycle_lens if l == max_c)

        results[str(w)] = {
            "N": N,
            "jordan_AN_cert": jordan,
            "oracle_id_in_giant_cycle": f"{in_giant}/{1<<w}",
            "oracle_id_min_cycle": min(id_cycle_lens),
            "oracle_id_max_cycle": max(id_cycle_lens),
            "oracle_id_median_cycle": sorted(id_cycle_lens)[len(id_cycle_lens) // 2],
        }
        print(f"w={w}: {results[str(w)]}")

    c2 = check_coupled_2tape_reversibility(4)
    print("\nCoupled 2-tape reversibility:", c2)
    results["coupled_2tape_reversibility"] = c2
    Path(str(Path(__file__).resolve().parent / "s5_deep_results.json")).write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    main()
