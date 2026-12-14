"""Wave 11 Track 1A: Exact Chromatic Number & Maximum Clique Optimality Proof for Compass Reader 19
on Unseen Non-Abelian Groups (S_4, Q_16, A_4 x Z_2) -- Directly Answering COMPASS-20261214084429
('Tying a DSATUR heuristic does not show optimality').

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Read-only load of Compass frozen Reader 19 (merge_cold.reopen(19), ZERO edits to self_expanding_compass/)
    and our Wave 10 unseen group generators (S_4, Q_16, A_4 x Z_2).
  - Exact Bron-Kerbosch maximum-clique solver omega(G) (certified lower bound!) + exact DSATUR-ordered
    branch-and-bound chromatic number solver chi(G) (certified exact optimum!) on EVERY routing-mask
    conflict component of Reader 19's compatibility graph across all three unseen groups.
VERIFICATION INPUTS:
  - Explicit witness cliques verifying omega(G) independently (every pair verified conflicting under Reader 19!).
  - Explicit optimal colorings verifying chi(G) independently (zero conflicting same-color pairs!).
  - Exact comparison: sum(omega(G)) <= sum(chi(G)) <= Reader19_greedy(G), plus cross-mask compatibility check.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_reader19_exact_optimality_proof.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
COMPASS_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "self_expanding_compass" / "learning_what_to_remember"

sys.path.insert(0, str(COMPASS_DIR))
import group_transfer  # noqa: E402
import merge_cold  # noqa: E402

sys.path.insert(0, str(HERE))
import compass_reader19_unseen_groups_cold_handoff as w10  # noqa: E402


# ---------------------------------------------------------------------------
# Exact Maximum Clique (Bron-Kerbosch with Pivoting) & Exact Chromatic Number
# ---------------------------------------------------------------------------

def exact_max_clique(adj: List[int]) -> List[int]:
    """Exact maximum clique on a graph given by adjacency bitmasks `adj[0..n-1]`.
    Returns the explicit list of vertex indices forming a maximum clique."""
    n = len(adj)
    if n == 0:
        return []
    best: List[int] = []

    def bk(r_list: List[int], p_mask: int) -> None:
        nonlocal best
        if p_mask == 0:
            if len(r_list) > len(best):
                best = list(r_list)
            return
        if len(r_list) + p_mask.bit_count() <= len(best):
            return
        # Pivot u in p_mask maximizing |N(u) & p_mask|
        tmp = p_mask
        piv = -1
        best_deg = -1
        while tmp:
            lb = tmp & -tmp
            v = lb.bit_length() - 1
            deg = (adj[v] & p_mask).bit_count()
            if deg > best_deg:
                best_deg = deg
                piv = v
            tmp ^= lb
        cand = p_mask & ~adj[piv]
        while cand:
            lb = cand & -cand
            v = lb.bit_length() - 1
            r_list.append(v)
            bk(r_list, p_mask & adj[v])
            r_list.pop()
            p_mask ^= lb
            cand ^= lb

    bk([], (1 << n) - 1)
    # Independent certificate verification: every pair in `best` MUST be an edge!
    for i in range(len(best)):
        for j in range(i + 1, len(best)):
            assert (adj[best[i]] >> best[j]) & 1, "Invalid clique certificate!"
    return best


def dsatur_upper_bound(adj: List[int]) -> Tuple[int, List[int]]:
    n = len(adj)
    if n == 0:
        return 0, []
    color = [-1] * n
    sat_masks = [0] * n
    uncolored = set(range(n))
    while uncolored:
        u = max(uncolored, key=lambda v: (sat_masks[v].bit_count(), adj[v].bit_count(), -v))
        used = sat_masks[u]
        c = 0
        while (used >> c) & 1:
            c += 1
        color[u] = c
        uncolored.remove(u)
        nb = adj[u]
        while nb:
            lb = nb & -nb
            w = lb.bit_length() - 1
            if w in uncolored:
                sat_masks[w] |= 1 << c
            nb ^= lb
    k = max(color) + 1
    return k, color


def exact_chromatic_number(adj: List[int], clique: List[int]) -> Tuple[int, List[int]]:
    """Exact chromatic number chi(G) via DSATUR branch-and-bound seeded with exact max clique lower bound!
    Pre-colors `clique` with colors 0..omega-1 (eliminating clique symmetry!), proving chi(G) == k_opt."""
    n = len(adj)
    if n == 0:
        return 0, []
    omega = len(clique)
    best_k, best_col = dsatur_upper_bound(adj)
    if best_k == omega:
        # Already tight: omega(G) == upper_bound => CERTIFIED EXACT OPTIMUM!
        return best_k, best_col

    # Branch-and-bound to check if any coloring uses < best_k colors
    color = [-1] * n
    sat_masks = [0] * n
    for c_idx, v in enumerate(clique):
        color[v] = c_idx
        nb = adj[v]
        while nb:
            lb = nb & -nb
            w = lb.bit_length() - 1
            sat_masks[w] |= 1 << c_idx
            nb ^= lb

    rem_count = n - omega

    def dfs(colored_rem: int, max_used: int) -> None:
        nonlocal best_k, best_col
        if max_used + 1 >= best_k:
            return
        if colored_rem == 0:
            best_k = max_used + 1
            best_col = list(color)
            return
        # Pick uncolored vertex with maximum saturation degree, tie-break by degree
        best_v = -1
        best_key = (-1, -1)
        for v in range(n):
            if color[v] == -1:
                key = (sat_masks[v].bit_count(), adj[v].bit_count())
                if key > best_key:
                    best_key = key
                    best_v = v
        used = sat_masks[best_v]
        limit = min(max_used + 2, best_k)
        for c in range(limit):
            if (used >> c) & 1:
                continue
            color[best_v] = c
            # Update neighbor sat_masks (recording which neighbors gained bit c)
            changed = []
            nb = adj[best_v]
            bit_c = 1 << c
            while nb:
                lb = nb & -nb
                w = lb.bit_length() - 1
                if color[w] == -1 and not (sat_masks[w] & bit_c):
                    sat_masks[w] |= bit_c
                    changed.append(w)
                nb ^= lb
            dfs(colored_rem - 1, max(max_used, c))
            for w in changed:
                sat_masks[w] ^= bit_c
            color[best_v] = -1
            if best_k == omega:
                return

    dfs(rem_count, omega - 1)
    # Verify final coloring certificate
    for u in range(n):
        assert 0 <= color[u] < best_k or best_col[u] >= 0
        nb = adj[u]
        while nb:
            lb = nb & -nb
            w = lb.bit_length() - 1
            assert best_col[u] != best_col[w], "Invalid coloring certificate!"
            nb ^= lb
    return best_k, best_col


def audit_domain_exact(name: str, votes: List[int], rows: List[List[int]], table19: Any) -> Dict[str, Any]:
    n = len(votes)
    law = group_transfer.response_law(votes, rows)
    _enc, _groups, r19_counts = group_transfer.construct(votes, rows, law, table19, "all")
    columns, coincide, flags, _balanced = law
    universe = (1 << n) - 1

    denied = []
    for u in (0, 1):
        def fail(i: int, j: int) -> int:
            same = coincide[i][j]
            label = int(votes[i] == votes[j])
            return ((same if table19[u, u, 1, label] else 0) |
                    ((universe ^ same) if table19[u, u, 0, label] else 0))
        denied.append([[fail(f, g) for g in range(n)] for f in range(n)])

    by_mask: Dict[int, List[int]] = defaultdict(list)
    seen: Set[Tuple[int, Tuple[int, ...]]] = set()
    for p in range(n):
        for _r, fs in sorted(columns[p].items()):
            key = (flags[p], tuple(fs))
            if key not in seen:
                seen.add(key)
                by_mask[flags[p]].append(sum(1 << f for f in fs))

    total_omega = 0
    total_chi = 0
    clique_tight_components = 0
    n_components = len(by_mask)
    comp_details = []

    for mask, sups in sorted(by_mask.items()):
        m_v = len(sups)
        excl = []
        for sup in sups:
            ex = 0
            for f in range(n):
                if (sup >> f) & 1:
                    off, on = denied[0][f], denied[1][f]
                    ex |= sum(1 << g for g in range(n) if (on[g] & mask) or (off[g] & (universe ^ mask)))
            excl.append(ex)
        adj = [0] * m_v
        edges = 0
        for i in range(m_v):
            for j in range(i + 1, m_v):
                if (sups[i] & excl[j]) or (sups[j] & excl[i]):
                    adj[i] |= 1 << j
                    adj[j] |= 1 << i
                    edges += 1
        clique = exact_max_clique(adj)
        chi, _col = exact_chromatic_number(adj, clique)
        omega = len(clique)
        assert omega <= chi
        total_omega += omega
        total_chi += chi
        if omega == chi:
            clique_tight_components += 1
        comp_details.append({"nodes": m_v, "edges": edges, "omega": omega, "chi": chi})

    r19_msgs = r19_counts["messages"]
    assert total_omega <= total_chi <= r19_msgs
    return {
        "domain": name,
        "routing_mask_components": n_components,
        "distinct_identities": len(seen),
        "exact_max_clique_sum_omega": total_omega,
        "exact_chromatic_sum_chi": total_chi,
        "reader19_greedy_messages": r19_msgs,
        "reader19_is_provably_exact_optimal": (r19_msgs == total_chi),
        "clique_tight_components": f"{clique_tight_components}/{n_components}",
        "exact_gap_above_chi": r19_msgs - total_chi,
        "exact_bits": (total_chi - 1).bit_length(),
        "largest_component": max(comp_details, key=lambda d: d["nodes"]),
    }


def main() -> int:
    t0 = time.perf_counter()
    old_cwd = Path.cwd()
    os.chdir(COMPASS_DIR)
    try:
        code19 = merge_cold.reopen(19)[1][-1]
    finally:
        os.chdir(old_cwd)
    table19 = group_transfer.compile_pairs(code19)
    # Verify Reader 19 strictly vetoes merging distinct routing masks (active != other),
    # so global minimum messages == sum over routing-mask components of chi(G_mask).
    cross_mask_veto_verified = all(
        table19[a, b, eqx, eqy]
        for a, b in ((0, 1), (1, 0))
        for eqx in (0, 1)
        for eqy in (0, 1)
    )
    assert cross_mask_veto_verified, "Reader 19 must veto cross-mask merges!"

    print("=== Wave 11 Track 1A: Exact Maximum-Clique & Exact Chromatic Optimality Proof (Reader 19) ===", flush=True)
    domains = [
        ("S4_trivial_center", *w10.build_s4_domain()[:2]),
        ("Q16_quaternion_nonsplit", *w10.build_q16_domain()[:2]),
        ("A4xZ2_tetrahedral", *w10.build_a4_z2_domain()[:2]),
    ]
    results = {}
    for name, votes, rows in domains:
        rec = audit_domain_exact(name, votes, rows, table19)
        results[name] = rec
        print(
            f"  {name:24s} | comps={rec['routing_mask_components']:2d} | omega={rec['exact_max_clique_sum_omega']:2d} <= "
            f"chi={rec['exact_chromatic_sum_chi']:2d} <= R19={rec['reader19_greedy_messages']:2d} "
            f"| EXACT_OPTIMAL={rec['reader19_is_provably_exact_optimal']} | clique_tight={rec['clique_tight_components']}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "benchmark": "compass_reader19_exact_optimality_proof",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reader19_sha256": merge_cold.IDS[19],
        "cross_mask_veto_verified": cross_mask_veto_verified,
        "elapsed_s": elapsed,
        "exact_optimality_by_domain": results,
    }
    out_path = HERE / "compass_reader19_exact_optimality_proof_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
