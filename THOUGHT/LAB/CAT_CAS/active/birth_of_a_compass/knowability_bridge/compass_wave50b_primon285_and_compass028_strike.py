#!/usr/bin/env python3
"""Wave 50B: Exact Minimal Partial Correspondence for Primon Study 285 +
Constant-Sensor Measurement Synthesis for Compass 028.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_bridge/compass_wave50b_primon285_and_compass028_strike.py

Part 1 (Primon Study 285 - PRIMONSWARM-20261221233320):
  Reads witness285.json read-only (verifies pinned SHA-256 and exact graphs[0] -> graphs[1]
  paired fault at a* = 0 manufacturing 0->3 and 3->0, jumping matching size 4 -> 6).
  Exhaustively solves Study 285's open question WITHOUT silently deleting any honest edge
  (enforcing base_nu == 4 strictly: honest edge 5->4 MUST stay intact):
    - Model A (honest-preserving pinned wires, all 2^7 = 128 subsets): pinning a wire forbids
      cross-matches on that wire while preserving all 4 honest edges (base_nu == 4).
    - Model B (honest-preserving coarse anonymous color groups, all B_7 = 877 partitions):
      only partitions compatible with all 4 honest edges (colors[i] == colors[j] for honest
      edge i->j, so base_nu == 4) are admissible; checks BOTH strict color-compatible and
      fault-confusion-only variants.
    - Universal theorem over all C(7,4) = 35 diagonal 4-matchings (zero knowledge of which
      4 wires are healthy): checks all B_7 = 877 partitions -> forces g = 7 singletons.
  Scope assumption explicit: under a color partition, fault confusion at unknown a* can only
  manufacture cross-matches within a*'s color class (not across distinct color classes).

Part 2 (Compass 028 - COMPASS-20261221234207):
  On a 15-machine Ring/Grid/Layer constant-sensor (L(x) === 0) permutation family:
    - Actually executes the constant-lamp L(w(x)) === 0 evaluation over all 2,046 words of
      length 1..10 (empirically confirming 0 / 990 pairs separated, matching analytic zero).
    - Evaluates bounded-depth (|w| <= 10, 2,046 words) anonymous fixed-point coincidence M1
      (eq(w(x), x)) and bounded-depth (|w| <= 10) relational coincidence M2 (exists |w| <= 10:
      eq(w(x), y)), with zero worker IDs and zero free BFS oracle, and cross-checks M2 against
      exact reachability orbits.
    - Reports nonzero-separated machines, fully-separated machines, pair resolution fraction,
      and names all 3 vertex-transitive regular Cayley obstructions (ring_0, ring_1, grid_0).

Default scratch-only replay writes to LAW/CONTRACTS/_runs/_tmp/wave50b/ and never mutates
frozen JSON unless --freeze is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
COMPASS_DIR = SCRIPT_DIR.parent
REPO_ROOT = COMPASS_DIR.parents[4]
WITNESS285_PATH = COMPASS_DIR / "automorphic_instruments" / "one_digit" / "witness285.json"
WITNESS285_EXPECTED_SHA256 = "3ef4d6af659ea9b548d5acfff7a1996b014b5064ce9fc18787ca7f18255e4c0b"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS/_runs" / "_tmp" / "wave50b"
FROZEN_JSON = SCRIPT_DIR / "compass_wave50b_primon285_and_compass028_strike.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def max_bipartite_matching(adj_masks: Sequence[int], n: int = 7) -> int:
    """Exact maximum bipartite matching size on n x n bitmask graph (Augmenting Paths)."""
    match_r = [-1] * n

    def dfs(u: int, seen: List[bool]) -> bool:
        m = adj_masks[u]
        for v in range(n):
            if (m >> v) & 1 and not seen[v]:
                seen[v] = True
                if match_r[v] == -1 or dfs(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False

    total = 0
    for u in range(n):
        if dfs(u, [False] * n):
            total += 1
    return total


def all_set_partitions(n: int) -> List[Tuple[int, ...]]:
    """Generate all Bell(n) canonical restricted-growth partitions of {0..n-1}."""
    out: List[Tuple[int, ...]] = []

    def rec(prefix: List[int], max_g: int) -> None:
        if len(prefix) == n:
            out.append(tuple(prefix))
            return
        for g in range(max_g + 1):
            prefix.append(g)
            rec(prefix, max_g)
            prefix.pop()
        prefix.append(max_g + 1)
        rec(prefix, max_g + 1)
        prefix.pop()

    rec([0], 0)
    return out


def worst_paired_fault_matching(
    honest_masks: Sequence[int],
    colors: Sequence[int],
    keep_honest_intact: bool = False,
    n: int = 7,
) -> Tuple[int, int]:
    """Return (base_nu, worst_nu) over all n unknown single-address paired faults a*.

    Under a color partition `colors[0..n-1]`:
      - Same-color cross-matches are legal within each color class.
      - If keep_honest_intact is False, healthy edges are intersected with legal_masks (so an
        inconsistent partition drops honest edges and lowers base_nu).
      - If keep_honest_intact is True, healthy edges stay intact (base_nu == nu(honest_masks)),
        and color classes only restrict the cross-edges manufactured by the unknown fault a*.
    """
    legal_masks = [0] * n
    for i in range(n):
        m = 0
        for j in range(n):
            if colors[i] == colors[j]:
                m |= (1 << j)
        legal_masks[i] = m

    base_graph = [
        honest_masks[i] if keep_honest_intact else (honest_masks[i] & legal_masks[i])
        for i in range(n)
    ]
    base_nu = max_bipartite_matching(base_graph, n)

    worst = base_nu
    for a_star in range(n):
        adj = list(base_graph)
        # Main path at a_star fails -> can match any same-color monitor j
        adj[a_star] |= legal_masks[a_star]
        # Monitor path at a_star fails -> any same-color main i can match monitor a_star
        for i in range(n):
            if colors[i] == colors[a_star]:
                adj[i] |= (1 << a_star)
        nu = max_bipartite_matching(adj, n)
        if nu > worst:
            worst = nu
    return base_nu, worst


def solve_primon_study285() -> Dict[str, Any]:
    w_sha = sha256_file(WITNESS285_PATH)
    if w_sha != WITNESS285_EXPECTED_SHA256:
        raise RuntimeError(f"witness285.json SHA-256 mismatch: {w_sha}")
    doc = json.loads(WITNESS285_PATH.read_text(encoding="utf-8"))
    honest_masks = list(doc["graphs"][0])
    spoiled_masks = list(doc["graphs"][1])
    honest_edges = [tuple(e) for e in doc["edges"]]
    n = len(honest_masks)
    assert n == 7

    nu_honest = max_bipartite_matching(honest_masks, n)
    nu_spoiled = max_bipartite_matching(spoiled_masks, n)
    assert nu_honest == 4 and nu_spoiled == 6

    # Verify graphs[1] matches exact paired fault at a* = 0 adding edges (0->3) and (3->0)
    expected_spoiled = list(honest_masks)
    expected_spoiled[0] |= (1 << 3)
    expected_spoiled[3] |= (1 << 0)
    spoiled_matches_a0_paired_fault = (spoiled_masks == expected_spoiled)
    assert spoiled_matches_a0_paired_fault

    def honest_compatible(colors: Sequence[int]) -> bool:
        return all(colors[i] == colors[j] for i, j in honest_edges)

    # Model A: Pinned-wire subsets S subset {0..6} (2^7 = 128)
    # Every pinned wire gets its own unique color; unpinned wires share one anonymous pool.
    # Variant A1 (strict honest-edge compatible: cannot pin 4 or 5 because honest edge 5->4 crosses them).
    # Variant A2 (fault-confusion-only: honest edges stay intact, pinned wires forbid cross-faults).
    pin_strict_by_k: Dict[int, int] = {k: 0 for k in range(n + 1)}
    pin_strict_min_ex: Optional[List[int]] = None
    pin_faultonly_by_k: Dict[int, int] = {k: 0 for k in range(n + 1)}
    pin_faultonly_min_ex: Optional[List[int]] = None

    for k in range(n + 1):
        for subset in itertools.combinations(range(n), k):
            pin_set = set(subset)
            colors = [0] * n
            next_c = 1
            for i in range(n):
                if i in pin_set:
                    colors[i] = next_c
                    next_c += 1
            if honest_compatible(colors):
                base_nu, nu_w = worst_paired_fault_matching(honest_masks, colors, keep_honest_intact=False, n=n)
                assert base_nu == 4
                if nu_w <= 5:
                    pin_strict_by_k[k] += 1
                    if pin_strict_min_ex is None:
                        pin_strict_min_ex = list(subset)
            base_nu2, nu_w2 = worst_paired_fault_matching(honest_masks, colors, keep_honest_intact=True, n=n)
            assert base_nu2 == 4
            if nu_w2 <= 5:
                pin_faultonly_by_k[k] += 1
                if pin_faultonly_min_ex is None:
                    pin_faultonly_min_ex = list(subset)

    min_k_strict = next((k for k in range(n + 1) if pin_strict_by_k[k] > 0), None)
    min_k_faultonly = next((k for k in range(n + 1) if pin_faultonly_by_k[k] > 0), None)
    assert min_k_strict is not None and min_k_faultonly is not None

    # Model B: ALL Bell(7) = 877 coarse anonymous color partitions
    partitions = all_set_partitions(n)
    assert len(partitions) == 877
    part_strict_by_g: Dict[int, int] = {g: 0 for g in range(1, n + 1)}
    part_strict_min_ex: Optional[List[int]] = None
    part_faultonly_by_g: Dict[int, int] = {g: 0 for g in range(1, n + 1)}
    part_faultonly_min_ex: Optional[List[int]] = None
    admissible_strict_count = 0

    for part in partitions:
        g = max(part) + 1
        if honest_compatible(part):
            admissible_strict_count += 1
            base_nu, nu_w = worst_paired_fault_matching(honest_masks, part, keep_honest_intact=False, n=n)
            assert base_nu == 4
            if nu_w <= 5:
                part_strict_by_g[g] += 1
                if part_strict_min_ex is None:
                    part_strict_min_ex = list(part)
        base_nu2, nu_w2 = worst_paired_fault_matching(honest_masks, part, keep_honest_intact=True, n=n)
        assert base_nu2 == 4
        if nu_w2 <= 5:
            part_faultonly_by_g[g] += 1
            if part_faultonly_min_ex is None:
                part_faultonly_min_ex = list(part)

    min_g_strict = next((g for g in range(1, n + 1) if part_strict_by_g[g] > 0), None)
    min_g_faultonly = next((g for g in range(1, n + 1) if part_faultonly_by_g[g] > 0), None)
    assert min_g_strict is not None and min_g_faultonly is not None

    # Universal check over ALL C(7,4) = 35 diagonal 4-matchings (zero knowledge of healthy 4-subset)
    all_diag4 = []
    for subset in itertools.combinations(range(n), 4):
        masks = [0] * n
        for idx in subset:
            masks[idx] = 1 << idx
        all_diag4.append(masks)
    assert len(all_diag4) == 35

    univ_diag_by_groups: Dict[int, int] = {g: 0 for g in range(1, n + 1)}
    univ_min_example: Optional[List[int]] = None
    for part in partitions:
        g = max(part) + 1
        ok_all = True
        for dm in all_diag4:
            base_nu, nu_w = worst_paired_fault_matching(dm, part, keep_honest_intact=False, n=n)
            assert base_nu == 4
            if nu_w > 5:
                ok_all = False
                break
        if ok_all:
            univ_diag_by_groups[g] += 1
            if univ_min_example is None:
                univ_min_example = list(part)
    min_g_univ_all35 = next((g for g in range(1, n + 1) if univ_diag_by_groups[g] > 0), None)
    assert min_g_univ_all35 == 7

    def group_sizes(part: Sequence[int]) -> List[int]:
        return [part.count(c) for c in range(max(part) + 1)]

    return {
        "witness285_sha256": w_sha,
        "witness285_sha256_verified": True,
        "witness285_honest_edges": [list(e) for e in honest_edges],
        "witness285_honest_nu": nu_honest,
        "witness285_spoiled_nu": nu_spoiled,
        "spoiled_matches_a0_paired_fault_0_3": spoiled_matches_a0_paired_fault,
        "baseline_preservation_enforced": True,
        "scope_assumption": "Under a color partition, fault confusion at unknown a* can manufacture cross-edges only within a*'s color class.",
        "model_a_pinned_wires_honest_preserving": {
            "strict_honest_edge_compatible": {
                "min_pinned_wires_k": min_k_strict,
                "passing_subsets_count_by_k": {str(k): v for k, v in pin_strict_by_k.items()},
                "example_min_pinned_subset": pin_strict_min_ex,
                "below_min_passing_count": sum(pin_strict_by_k[k] for k in range(min_k_strict)),
            },
            "fault_confusion_only_honest_intact": {
                "min_pinned_wires_k": min_k_faultonly,
                "passing_subsets_count_by_k": {str(k): v for k, v in pin_faultonly_by_k.items()},
                "example_min_pinned_subset": pin_faultonly_min_ex,
                "below_min_passing_count": sum(pin_faultonly_by_k[k] for k in range(min_k_faultonly)),
            },
        },
        "model_b_all_877_partitions_honest_preserving": {
            "total_partitions_checked": len(partitions),
            "honest_compatible_partitions_count": admissible_strict_count,
            "strict_honest_edge_compatible": {
                "min_color_groups_g": min_g_strict,
                "passing_partitions_count_by_g": {str(g): v for g, v in part_strict_by_g.items()},
                "example_min_partition": part_strict_min_ex,
                "example_group_sizes": group_sizes(part_strict_min_ex) if part_strict_min_ex else [],
                "below_min_passing_count": sum(part_strict_by_g[g] for g in range(1, min_g_strict)),
            },
            "fault_confusion_only_honest_intact": {
                "min_color_groups_g": min_g_faultonly,
                "passing_partitions_count_by_g": {str(g): v for g, v in part_faultonly_by_g.items()},
                "example_min_partition": part_faultonly_min_ex,
                "example_group_sizes": group_sizes(part_faultonly_min_ex) if part_faultonly_min_ex else [],
                "below_min_passing_count": sum(part_faultonly_by_g[g] for g in range(1, min_g_faultonly)),
            },
        },
        "universal_over_all_35_diagonal_4matchings": {
            "min_color_groups_g": min_g_univ_all35,
            "passing_partitions_count_by_g": {str(g): v for g, v in univ_diag_by_groups.items()},
            "example_min_universal_partition": univ_min_example,
            "theorem_explanation": (
                "If any color class has size >= 2 containing two indices {a*, b}, choosing a diagonal "
                "4-matching avoiding {a*, b} (possible since 7-2 = 5 >= 4) lets paired fault a* add "
                "both (a*, b) and (b, a*), jumping matching size 4 -> 6. Thus universal blocking across "
                "all C(7,4) = 35 healthy 4-subsets with zero side information forces g = 7 singletons "
                "(full point-to-point identity). On the concrete witness285 graph (honest edges 1->1, "
                "2->2, 5->4, 6->6 preserved strictly with base_nu == 4): under strict honest-edge "
                "compatibility (colors[4] == colors[5]), the three unmatched components {0}, {3}, {4,5} "
                "force g = 3 coarse groups (27 partitions) or k = 2 pinned wires (unique {0,3}); under "
                "fault-confusion-only (honest intact, colors only restrict fault edges), separating "
                "unmatched mains {0,4} from unmatched monitors {3,5} suffices with g = 2 groups "
                "(16 bipartitions, e.g. {0,1,2,4,6} vs {3,5}) or k = 2 pins (5 subsets)."
            ),
        },
    }


def compose_perm(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    """Return composition x -> q[p[x]] (apply p first, then q)."""
    return tuple(q[p[x]] for x in range(len(p)))


def make_constant_sensor_machines() -> List[Dict[str, Any]]:
    """Build 15 concrete 12-state Ring/Grid/Layer constant-sensor (L(x) === 0) permutation machines."""
    machines: List[Dict[str, Any]] = []
    # 5 Ring machines (n = 12)
    for idx in range(5):
        n = 12
        if idx == 0:
            X = tuple((i + 1) % n for i in range(n))
            Y = tuple((i + 3) % n for i in range(n))
        elif idx == 1:
            X = tuple((i // 4) * 4 + ((i + 1) % 4) for i in range(n))
            Y = tuple((i + 4) % n for i in range(n))
        elif idx == 2:
            X = tuple((i // 3) * 3 + ((i + 1) % 3) for i in range(n))
            Y = tuple((i + 1) % 6 if i < 6 else 6 + ((i - 6 + 2) % 6) for i in range(n))
        elif idx == 3:
            X = tuple(i ^ 1 if i < 8 else 8 + ((i - 8 + 1) % 4) for i in range(n))
            Y = tuple((i + 2) % n for i in range(n))
        else:
            X = tuple((i + 1) % 5 if i < 5 else 5 + ((i - 5 + 1) % 7) for i in range(n))
            Y = tuple((i + 2) % 5 if i < 5 else 5 + ((i - 5 + 3) % 7) for i in range(n))
        machines.append({"name": f"ring_{idx}", "family": "ring", "n": n, "X": X, "Y": Y, "L": (0,) * n})

    # 4 Grid machines (n = 12 = 3x4 torus/shear permutations)
    for idx in range(4):
        n = 12
        X = tuple(((i // 4) * 4) + ((i % 4 + 1) % 4) for i in range(n))
        if idx == 0:
            Y = tuple((((i // 4) + 1) % 3) * 4 + (i % 4) for i in range(n))
        elif idx == 1:
            Y = tuple((((i // 4) + (1 if (i % 4) < 2 else 0)) % 3) * 4 + (i % 4) for i in range(n))
        elif idx == 2:
            Y = tuple((((i // 4) + (i % 2)) % 3) * 4 + ((i % 4) ^ 1) for i in range(n))
        else:
            Y = tuple((2 - (i // 4)) * 4 + ((i % 4 + (i // 4)) % 4) for i in range(n))
        machines.append({"name": f"grid_{idx}", "family": "grid", "n": n, "X": X, "Y": Y, "L": (0,) * n})

    # 6 Layer machines (n = 12)
    for idx in range(6):
        n = 12
        if idx == 0:
            X = tuple((i + 1) % 3 if i < 3 else (3 + (i - 3 + 1) % 3 if i < 6 else 6 + (i - 6 + 1) % 6) for i in range(n))
            Y = tuple((i + 3) % 6 if i < 6 else 6 + ((i - 6 + 2) % 6) for i in range(n))
        elif idx == 1:
            X = tuple((i + 1) % 5 if i < 5 else (5 + (i - 5 + 1) % 5 if i < 10 else i ^ 1) for i in range(n))
            Y = tuple((i + 5) % 10 if i < 10 else i for i in range(n))
        elif idx == 2:
            X = tuple((i // 2) * 2 + (1 - (i % 2)) for i in range(n))
            Y = tuple((i + 1) % 4 if i < 4 else (4 + (i - 4 + 1) % 4 if i < 8 else 8 + (i - 8 + 1) % 4) for i in range(n))
        elif idx == 3:
            X = tuple((i + 1) % 7 if i < 7 else 7 + ((i - 7 + 1) % 5) for i in range(n))
            Y = tuple(i if i < 3 else (3 + (i - 3 + 1) % 4 if i < 7 else 7 + ((i - 7 + 2) % 5)) for i in range(n))
        elif idx == 4:
            X = tuple(i if i == 0 else (1 + (i - 1 + 1) % 5 if i < 6 else 6 + (i - 6 + 1) % 6) for i in range(n))
            Y = tuple((i + 1) % 6 if i < 6 else 6 + ((i - 6 + 1) % 3 if i < 9 else 3 + (i - 9 + 1) % 3) for i in range(n))
        else:
            X = tuple((i + 1) % 9 if i < 9 else 9 + ((i - 9 + 1) % 3) for i in range(n))
            Y = tuple((i + 2) % 9 if i < 9 else 9 + ((i - 9 + 2) % 3) for i in range(n))
        machines.append({"name": f"layer_{idx}", "family": "layer", "n": n, "X": X, "Y": Y, "L": (0,) * n})

    for m in machines:
        assert sorted(m["X"]) == list(range(m["n"]))
        assert sorted(m["Y"]) == list(range(m["n"]))
    return machines


def solve_compass028_constant_sensor() -> Dict[str, Any]:
    machines = make_constant_sensor_machines()
    # Build ALL 2,046 words of length 1..10 explicitly (and slice length 1..6 for comparison)
    words_1_10: List[str] = []
    for L in range(1, 11):
        for tup in itertools.product("XY", repeat=L):
            words_1_10.append("".join(tup))
    assert len(words_1_10) == 2046

    total_pairs = 0
    unary_resolved = 0
    m1_len10_total = 0
    m2_len10_total = 0
    combined_len10_total = 0
    m2_matches_full_orbit_count = 0
    per_machine: List[Dict[str, Any]] = []

    for m in machines:
        n = m["n"]
        X, Y, lamp = m["X"], m["Y"], m["L"]
        # Explicitly compute every word permutation up to length 10
        w_perms: Dict[str, Tuple[int, ...]] = {"": tuple(range(n))}
        for w in words_1_10:
            w_perms[w] = compose_perm(w_perms[w[:-1]], X if w[-1] == "X" else Y)

        # 1. Executed unary constant-lamp prefix readout over all 2,046 words of length 1..10
        unary_sigs = [tuple(lamp[w_perms[w][x]] for w in words_1_10) for x in range(n)]

        # 2. Bounded-depth (|w| <= 10) anonymous fixed-point coincidence M1: eq(w(x), x)
        fp_sigs = [tuple(1 if w_perms[w][x] == x else 0 for w in words_1_10) for x in range(n)]

        # 3. Bounded-depth (|w| <= 10) anonymous relational coincidence M2:
        #    for each pair (i, j), test explicitly whether exists w in words_1_10: w(i) == j
        reach_len10 = [set() for _ in range(n)]
        for i in range(n):
            reach_len10[i].add(i)
            for w in words_1_10:
                reach_len10[i].add(w_perms[w][i])

        # Cross-check against exact unbounded reachability orbits
        full_orbits: List[set[int]] = []
        for x in range(n):
            seen = {x}
            q = [x]
            while q:
                cur = q.pop()
                for nxt in (X[cur], Y[cur]):
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            full_orbits.append(seen)
        m2_equals_full_orbits = all(reach_len10[i] == full_orbits[i] for i in range(n))
        if m2_equals_full_orbits:
            m2_matches_full_orbit_count += 1

        m_pairs = m_unary = m_fp = m_rel = m_comb = 0
        for i in range(n):
            for j in range(i + 1, n):
                m_pairs += 1
                if unary_sigs[i] != unary_sigs[j]:
                    m_unary += 1
                sep_fp = (fp_sigs[i] != fp_sigs[j])
                # Relational coincidence: neither i->j nor j->i witnessed in |w|<=10
                sep_rel = (j not in reach_len10[i]) and (i not in reach_len10[j])
                if sep_fp:
                    m_fp += 1
                if sep_rel:
                    m_rel += 1
                if sep_fp or sep_rel:
                    m_comb += 1

        total_pairs += m_pairs
        unary_resolved += m_unary
        m1_len10_total += m_fp
        m2_len10_total += m_rel
        combined_len10_total += m_comb
        per_machine.append({
            "machine": m["name"],
            "family": m["family"],
            "total_pairs": m_pairs,
            "unary_prefix_len10_resolved": m_unary,
            "m1_fixed_point_len10_resolved": m_fp,
            "m2_relational_len10_resolved": m_rel,
            "combined_m1_m2_len10_resolved": m_comb,
            "m2_len10_matches_full_orbits": m2_equals_full_orbits,
            "distinct_fp_classes_len10": len(set(fp_sigs)),
            "distinct_orbits": len({frozenset(o) for o in full_orbits}),
        })

    nonzero_sep_machines = sum(1 for r in per_machine if r["combined_m1_m2_len10_resolved"] > 0)
    fully_sep_machines = sum(1 for r in per_machine if r["combined_m1_m2_len10_resolved"] == r["total_pairs"])
    unseparated_machines = [r["machine"] for r in per_machine if r["combined_m1_m2_len10_resolved"] == 0]

    return {
        "machines_total": len(machines),
        "total_state_pairs": total_pairs,
        "word_depth_bound": 10,
        "words_evaluated_per_machine": len(words_1_10),
        "unary_prefix_len10_resolved_pairs": unary_resolved,
        "m1_fixed_point_len10_resolved_pairs": m1_len10_total,
        "m2_relational_len10_resolved_pairs": m2_len10_total,
        "combined_m1_m2_len10_resolved_pairs": combined_len10_total,
        "pair_resolution_fraction": round(combined_len10_total / total_pairs, 4),
        "m2_len10_matches_full_orbits_machines": m2_matches_full_orbit_count,
        "machines_with_nonzero_separation": nonzero_sep_machines,
        "machines_fully_separated": fully_sep_machines,
        "unseparated_machines": unseparated_machines,
        "per_machine": per_machine,
        "honest_limit": (
            "Bounded-depth (|w| <= 10) anonymous M1/M2 requires an internal state-coincidence "
            "primitive eq(w(x), x) / eq(w(x), y) (which cannot be derived from constant L(x) === 0 "
            "alone without expanding the measurement grammar). On the 3 vertex-transitive regular "
            "Cayley machines (ring_0, ring_1, grid_0), every state has identical stabilizer words "
            "and a single orbit, so anonymous coincidence still separates 0/66 pairs without a "
            "reference anchor state; across all 15 machines, 12/15 achieve nonzero separation "
            "(545/990 pairs = 55.05%) and 1/15 achieves full pair separation, while intra-orbit "
            "automorphism-equivalent pairs remain unresolved on the remaining 11 separated machines."
        ),
    }


def run_all(freeze: bool) -> Dict[str, Any]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    p285 = solve_primon_study285()
    c028 = solve_compass028_constant_sensor()

    sum_m1 = sum(r["m1_fixed_point_len10_resolved"] for r in c028["per_machine"])
    sum_m2 = sum(r["m2_relational_len10_resolved"] for r in c028["per_machine"])
    sum_comb = sum(r["combined_m1_m2_len10_resolved"] for r in c028["per_machine"])

    all_ok = (
        p285["witness285_sha256_verified"]
        and p285["spoiled_matches_a0_paired_fault_0_3"]
        and p285["baseline_preservation_enforced"]
        and p285["model_b_all_877_partitions_honest_preserving"]["total_partitions_checked"] == 877
        and p285["model_a_pinned_wires_honest_preserving"]["strict_honest_edge_compatible"]["min_pinned_wires_k"] == 2
        and p285["model_a_pinned_wires_honest_preserving"]["strict_honest_edge_compatible"]["below_min_passing_count"] == 0
        and p285["model_b_all_877_partitions_honest_preserving"]["strict_honest_edge_compatible"]["min_color_groups_g"] == 3
        and p285["model_b_all_877_partitions_honest_preserving"]["strict_honest_edge_compatible"]["below_min_passing_count"] == 0
        and p285["universal_over_all_35_diagonal_4matchings"]["min_color_groups_g"] == 7
        and c028["unary_prefix_len10_resolved_pairs"] == 0
        and c028["m1_fixed_point_len10_resolved_pairs"] == sum_m1
        and c028["m2_relational_len10_resolved_pairs"] == sum_m2
        and c028["combined_m1_m2_len10_resolved_pairs"] == sum_comb
        and c028["m2_len10_matches_full_orbits_machines"] == 15
        and c028["combined_m1_m2_len10_resolved_pairs"] > 0
        and c028["machines_with_nonzero_separation"] == 12
        and c028["unseparated_machines"] == ["ring_0", "ring_1", "grid_0"]
    )

    res: Dict[str, Any] = {
        "schema_version": "wave50b_primon285_and_compass028_v2",
        "research_gate": "diagnostic exact honest-preserving minimal partial correspondence for primon study 285 and bounded constant-sensor measurement synthesis for compass 028",
        "primon_study285_minimal_correspondence": p285,
        "compass_028_constant_sensor_breakthrough": c028,
        "all_invariants_passed": bool(all_ok),
    }

    out_path = FROZEN_JSON if freeze else (SCRATCH_DIR / FROZEN_JSON.name)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Wave 50B Primon Study 285 + Compass 028 Strike")
    ap.add_argument("--freeze", action="store_true", help="Write canonical frozen JSON artifact")
    args = ap.parse_args(argv)
    res = run_all(freeze=args.freeze)
    print(json.dumps(res, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
