"""Wave 41A witness-guided observation synthesis.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave41a_witness_guided_observations.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: COMPASS-20261220230416 witness-guided new observation synthesis for 44 complete-audit refusals and deadline-optimal tie-breaking
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation audit census and witness-guided observation hierarchy
Research-Gate: diagnostic finite witness-guided observation synthesis over 44 complete-audit refusal profiles
"""
from collections import Counter
from itertools import combinations, permutations, product
from math import factorial
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
REPORTS = Path(__file__).resolve().parents[2] / "knowability_reports"
if str(REPORTS) not in sys.path:
    sys.path.insert(0, str(REPORTS))
from challenge import challenge
from check_challenge import case, profiles


def group_worlds(cells):
    n = sum(len(c) for c in cells)
    choices = [tuple(permutations(c)) for c in cells]
    for rows in product(*choices):
        p = list(range(n))
        for c, row in zip(cells, rows):
            for v, img in zip(c, row):
                p[v] = img
        yield tuple(p)


def pair_ok(p, a, b):
    return (p[a] == a and p[b] == b) or (p[a] == b and p[b] == a)


def pair_sig(p, pairs):
    return tuple(pair_ok(p, a, b) for a, b in pairs)


def twin_maps(cells, goals):
    n = sum(len(c) for c in cells)
    marked = [c for c in cells if goals.intersection(c)][0]
    marks = [v for v in marked if v in goals]
    free = [v for v in marked if v not in goals]
    sup = (marks[0], free[0]) if len(marks) == 1 else (marks[0], marks[1])
    p0 = list(range(n))
    for c in cells:
        rest = [v for v in c if v not in sup]
        if rest:
            for i, v in enumerate(rest):
                p0[v] = rest[(i + 1) % len(rest)]
    p1 = list(p0)
    p1[sup[0]], p1[sup[1]] = p1[sup[1]], p1[sup[0]]
    return tuple(p0), tuple(p1), sup


def subset_pass(p, sset):
    return all(p[v] in sset for v in sset)


def invariant_set(sset, cells, goals):
    for c in cells:
        u = {v for v in c if v not in goals}
        part = sset & u
        if part and part != u:
            return False
    return True


def separates(fam, cells, goals):
    for c in cells:
        gs = [g for g in c if g in goals]
        if not gs:
            continue
        sig = {v: tuple(v in S for S in fam) for v in c}
        for g in gs:
            if sum(sig[v] == sig[g] for v in c) != 1:
                return False
    return True


def tier1_family(allowed, cells, goals):
    if not allowed or not separates(allowed, cells, goals):
        return False, None
    for S in allowed:
        if separates([S], cells, goals):
            return True, [S]
    for a, b in combinations(allowed, 2):
        if separates([a, b], cells, goals):
            return True, [a, b]
    return True, allowed


def fixed_points(cells, goals):
    fx = set(goals)
    for c in cells:
        u = [v for v in c if v not in goals]
        if len(u) == 1:
            fx.add(u[0])
    return fx


def min_singletons(cells, goals):
    fx = sorted(fixed_points(cells, goals))
    for sz in range(1, len(fx) + 1):
        for fam in combinations(fx, sz):
            bad = False
            for c in cells:
                remaining = [v for v in c if v not in fam]
                for g in c:
                    if g in goals and g not in fam and len(remaining) >= 2:
                        bad = True
                        break
                if bad:
                    break
            if not bad:
                return sz
    return 99


def deadline_eval(cells, goals, worlds, detail=False):
    n = len(worlds[0])
    pairs = list(combinations(range(n), 2))
    faults = [p for p in worlds if any(p[g] != g for g in goals)]
    if not faults:
        return {"faults": 0, "depth": 0}, [], pairs, 0
    masks = []
    for a, b in pairs:
        m = 0
        for i, p in enumerate(faults):
            if not pair_ok(p, a, b):
                m |= 1 << i
        masks.append(m)
    fmask = (1 << len(faults)) - 1
    uniq = list({m for m in masks if m})
    maximal = [m for m in uniq if not any(m != o and (m | o) == o for o in uniq)]
    memo = {}

    def can(rem, depth):
        if not rem:
            return True
        if depth <= 0:
            return False
        key = (rem, depth)
        if key in memo:
            return memo[key]
        if depth == 1:
            ans = any((m & rem) == rem for m in maximal)
            memo[key] = ans
            return ans
        bit = rem & -rem
        ans = False
        for m in maximal:
            if m & bit and can(rem & ~m, depth - 1):
                ans = True
                break
        memo[key] = ans
        return ans

    d = 1
    while not can(fmask, d):
        d += 1
    li = next(i for i, m in enumerate(masks) if can(fmask & ~m, d - 1))
    lc = masks[li].bit_count()
    mc = lc
    for m in sorted(uniq, key=lambda x: x.bit_count(), reverse=True):
        c = m.bit_count()
        if c <= lc:
            break
        if can(fmask & ~m, d - 1):
            mc = c
            break
    info = {
        "faults": len(faults),
        "depth": d,
        "lex_first": list(pairs[li]),
        "lex_first_coverage": lc,
        "max_first_coverage": mc,
        "gain": mc > lc,
    }
    if detail:
        first = pairs[li]
        if mc > lc:
            for i, m in enumerate(masks):
                if m.bit_count() == mc and can(fmask & ~m, d - 1):
                    first = pairs[i]
                    break
        comp = None
        rem = fmask & ~masks[pairs.index(first)]
        if rem:
            for i, m in enumerate(masks):
                if (m & rem) == rem:
                    comp = pairs[i]
                    break
        info["deadline_first"] = list(first)
        info["completion"] = list(comp) if comp is not None else None
    return info, masks, pairs, fmask


def audit_small(rec, exp):
    worlds = rec["worlds"]
    cells, goals, n = rec["cells"], rec["goals"], rec["n"]
    p0, p1 = rec["p0"], rec["p1"]
    H = [p for p in worlds if all(p[g] == g for g in goals)]
    B = [p for p in worlds if any(p[g] != g for g in goals)]
    ok = all(p0[g] == g for g in goals) and any(p1[g] != g for g in goals)
    ok = ok and pair_sig(p0, list(combinations(range(n), 2))) == pair_sig(
        p1, list(combinations(range(n), 2))
    )
    fh = [v for v in range(n) if all(h[v] == v for h in H)]
    d2 = False
    if len(fh) >= 2:
        ps = list(combinations(fh, 2))
        d2 = all(any(b[u] != u or b[v] != v for u, v in ps) for b in B)
    ok = ok and d2 == exp["t2"]
    min3 = None
    for sz in range(1, len(fh) + 1):
        if any(
            all(any(b[u] != u for u in fam) for b in B)
            for fam in combinations(fh, sz)
        ):
            min3 = sz
            break
    ok = ok and min3 == exp["min3"]
    qs = list(combinations(range(n), 2))
    allow4 = [
        q for q in qs
        if all({h[h[q[0]]], h[h[q[1]]]} == {q[0], q[1]} for h in H)
    ]
    d4 = all(
        any({b[b[q[0]]], b[b[q[1]]]} != {q[0], q[1]} for q in allow4)
        for b in B
    ) if allow4 else False
    ok = ok and not d4
    for k, (cleared, fam) in exp["t1"].items():
        if cleared:
            hs = all(
                all(subset_pass(p, S) for p in H) for S in fam
            )
            bs = all(
                any(not subset_pass(b, S) for S in fam) for b in B
            )
            ok = ok and hs and bs
        else:
            allowed = [
                frozenset(cb) for cb in combinations(range(n), k)
                if invariant_set(frozenset(cb), cells, goals)
            ]
            obs = False
            for c in cells:
                for u, v in combinations(c, 2):
                    if u in goals or v in goals:
                        if all((u in S) == (v in S) for S in allowed):
                            obs = True
                            break
                if obs:
                    break
            ok = ok and obs
    return ok


def split_count(c):
    return {"total": c.get("type_1", 0) + c.get("type_2", 0),
            "type_1": c.get("type_1", 0), "type_2": c.get("type_2", 0)}


def str_count(c):
    return {str(k): c[k] for k in sorted(c, key=lambda x: str(x))}


def main():
    all_profiles = 0
    refs = []
    sweep_eval = sweep_faults = sweep_need2 = sweep_gain = 0
    gain_by_n = Counter()
    for n in range(3, 9):
        for profile in profiles(n):
            all_profiles += 1
            cells, goals, history = case(profile, None)
            _, _, strong = challenge(range(n), history, goals)
            refused = strong is None
            gsize = 1
            for c in cells:
                gsize *= factorial(len(c))
            worlds = None
            if goals and gsize > 1:
                worlds = list(group_worlds(cells))
                info, _, _, _ = deadline_eval(cells, goals, worlds)
                sweep_eval += 1
                if info["faults"]:
                    sweep_faults += 1
                    if info["depth"] >= 2:
                        sweep_need2 += 1
                    if info["gain"]:
                        sweep_gain += 1
                        gain_by_n[n] += 1
            if refused:
                marked = [c for c in cells if goals.intersection(c)][0]
                marks = [v for v in marked if v in goals]
                typ = "type_1" if len(marks) == 2 else "type_2"
                p0, p1, sup = twin_maps(cells, goals)
                rec = {
                    "n": n, "profile": profile, "cells": cells, "goals": goals,
                    "typ": typ, "m": len(marked), "p0": p0, "p1": p1,
                    "support": sup, "worlds": worlds if gsize <= 5040 else None,
                }
                refs.append(rec)

    stats = {name: {"twin": Counter(), "strict": Counter()} for name in
             ("tier1_noncomp", "tier1_all", "tier2", "tier3", "tier4")}
    t1_twin_k = Counter()
    t1_strict_k = Counter()
    t1_twin_mink = Counter()
    t1_strict_mink = Counter()
    t1_nc_strict_k = Counter()
    t1_nc_strict_mink = Counter()
    t1_famsize = Counter()
    t3_mins = Counter()
    by_type_m = {"type_1": Counter(), "type_2": Counter()}
    twins_verified = tier0_resolved = 0
    small_checked = small_ok = 0

    for rec in refs:
        n, cells, goals = rec["n"], rec["cells"], rec["goals"]
        p0, p1, typ, m = rec["p0"], rec["p1"], rec["typ"], rec["m"]
        by_type_m[typ][str(m)] += 1
        pairs = list(combinations(range(n), 2))
        sig_ok = pair_sig(p0, pairs) == pair_sig(p1, pairs)
        preserve = all(
            {p[v] for v in c} == set(c) for p in (p0, p1) for c in cells
        )
        if sig_ok and preserve and all(p0[g] == g for g in goals) and any(
            p1[g] != g for g in goals
        ):
            twins_verified += 1
        if not sig_ok:
            tier0_resolved += 1

        t1_map = {}
        t1_twin_ks, t1_strict_ks, t1_nc_twin_ks, t1_nc_strict_ks = [], [], [], []
        for k in range(3, n):
            subsets = [frozenset(cb) for cb in combinations(range(n), k)]
            allowed = [S for S in subsets if invariant_set(S, cells, goals)]
            tw = any(subset_pass(p0, S) != subset_pass(p1, S) for S in allowed)
            cleared, fam = tier1_family(allowed, cells, goals)
            t1_map[k] = (cleared, fam)
            if tw:
                t1_twin_ks.append(k)
                t1_twin_k[k] += 1
                if k <= n - 2:
                    t1_nc_twin_ks.append(k)
            if cleared:
                t1_strict_ks.append(k)
                t1_strict_k[k] += 1
                if k <= n - 2:
                    t1_nc_strict_ks.append(k)
                    t1_nc_strict_k[k] += 1
        if t1_nc_twin_ks:
            stats["tier1_noncomp"]["twin"][typ] += 1
        if t1_nc_strict_ks:
            stats["tier1_noncomp"]["strict"][typ] += 1
            t1_nc_strict_mink[min(t1_nc_strict_ks)] += 1
        if t1_twin_ks:
            stats["tier1_all"]["twin"][typ] += 1
            t1_twin_mink[min(t1_twin_ks)] += 1
        if t1_strict_ks:
            stats["tier1_all"]["strict"][typ] += 1
            mk = min(t1_strict_ks)
            t1_strict_mink[mk] += 1
            t1_famsize[len(t1_map[mk][1])] += 1

        tw2 = any(
            ((p0[u] == u and p0[v] == v) != (p1[u] == u and p1[v] == v))
            for u, v in permutations(range(n), 2)
        )
        fp = fixed_points(cells, goals)
        # Strict check: an ordered pair (u, v) is H-invariant iff both u, v are fixed by all H,
        # and separates all harmful permutations iff every goal is covered by at least one H-fixed anchor pair.
        s2 = len(fp) >= 2 and goals.issubset(fp)
        if tw2:
            stats["tier2"]["twin"][typ] += 1
        if s2:
            stats["tier2"]["strict"][typ] += 1

        tw3 = any((p0[u] == u) != (p1[u] == u) for u in range(n))
        m3 = min_singletons(cells, goals)
        if tw3:
            stats["tier3"]["twin"][typ] += 1
        if m3 < 99:
            stats["tier3"]["strict"][typ] += 1
            t3_mins[m3] += 1

        tw4 = any(
            ({p0[p0[u]], p0[p0[v]]} == {u, v}) !=
            ({p1[p1[u]], p1[p1[v]]} == {u, v})
            for u, v in pairs
        )
        if tw4:
            stats["tier4"]["twin"][typ] += 1
        # Strict check for Tier 4: cannot clear if conflicting twin (p0, p1) agrees on ALL pi^2 pairs
        if tw4:
            # Only possible if twin itself was split; still verify directly when small
            s4 = True
            if rec["worlds"] is not None:
                H4 = [w for w in rec["worlds"] if all(w[g] == g for g in goals)]
                B4 = [w for w in rec["worlds"] if any(w[g] != g for g in goals)]
                safe4 = [pr for pr in pairs if all({w[w[pr[0]]], w[w[pr[1]]]} == set(pr) for w in H4)]
                s4 = all(any({w[w[pr[0]]], w[w[pr[1]]]} != set(pr) for pr in safe4) for w in B4)
            if s4:
                stats["tier4"]["strict"][typ] += 1

        exp = {"t2": s2, "min3": m3, "t1": t1_map}
        if rec["worlds"] is not None:
            small_checked += 1
            if audit_small(rec, exp):
                small_ok += 1

    c_cells = [[0], [1], [2], [3, 4, 5], [6, 7]]
    c_goals = {3, 4, 5, 6, 7}
    c_worlds = list(group_worlds(c_cells))
    cinfo, cmasks, cpairs, cfmask = deadline_eval(
        c_cells, c_goals, c_worlds, detail=True
    )
    example_ok = (
        cinfo["faults"] == 11 and cinfo["depth"] == 2 and
        cinfo["lex_first"] == [0, 3] and cinfo["lex_first_coverage"] == 8 and
        cinfo["deadline_first"] == [3, 6] and
        cinfo["max_first_coverage"] == 10 and cinfo["completion"] == [0, 4]
    )

    payload = {
        "research_gate": (
            "diagnostic finite witness-guided observation synthesis over 44 "
            "complete-audit refusal profiles"
        ),
        "part_a_exact_refusals": {
            "canonical_profiles_checked": all_profiles,
            "precise_mode_refusal_count": len(refs),
            "tier0_unordered_pairs_resolved": tier0_resolved,
            "tier0_unordered_pairs_unresolved": len(refs) - tier0_resolved,
            "conflicting_twins_verified": twins_verified,
            "type_counts": {
                "type_1_two_marks_one_class": sum(
                    1 for r in refs if r["typ"] == "type_1"
                ),
                "type_2_single_mark": sum(
                    1 for r in refs if r["typ"] == "type_2"
                ),
            },
            "type_1_mark_class_size_breakdown": str_count(by_type_m["type_1"]),
            "type_2_mark_class_size_breakdown": str_count(by_type_m["type_2"]),
        },
        "part_b_witness_hierarchy": {
            "witness_rule": (
                "harmless fixes the support pair while harmful swaps it, with "
                "the same cyclic derangement on every remaining class segment"
            ),
            "tier1a_unordered_k_sets_non_complement": {
                "range": "3 <= |S| <= n - 2 (excludes complement-of-singleton |S|=n-1)",
                "twin_split_H_invariant": split_count(stats["tier1_noncomp"]["twin"]),
                "strict_all_harmless": split_count(stats["tier1_noncomp"]["strict"]),
                "strict_all_harmless_by_k": str_count(t1_nc_strict_k),
                "strict_minimal_arity_distribution": str_count(t1_nc_strict_mink),
            },
            "tier1b_unordered_k_sets_including_n_minus_1": {
                "range": "3 <= |S| <= n - 1 (includes complement-of-singleton |S|=n-1)",
                "twin_split_H_invariant": split_count(stats["tier1_all"]["twin"]),
                "strict_all_harmless": split_count(stats["tier1_all"]["strict"]),
                "twin_split_by_k": str_count(t1_twin_k),
                "strict_all_harmless_by_k": str_count(t1_strict_k),
                "twin_split_minimal_arity_distribution": str_count(t1_twin_mink),
                "strict_minimal_arity_distribution": str_count(t1_strict_mink),
                "strict_minimal_family_size_distribution": str_count(t1_famsize),
                "minimum_arity_observed": min(t1_strict_k) if t1_strict_k else None,
            },
            "tier2_ordered_pair_anchor": {
                "condition": "pass iff pi(u)==u and pi(v)==v (single non-redundant ordered-pair tier)",
                "twin_split": split_count(stats["tier2"]["twin"]),
                "strict_all_harmless": split_count(stats["tier2"]["strict"]),
            },
            "tier3_singletons": {
                "condition": "pass iff pi(u)==u",
                "twin_split": split_count(stats["tier3"]["twin"]),
                "strict_all_harmless": split_count(stats["tier3"]["strict"]),
                "minimum_singletons_distribution": str_count(t3_mins),
            },
            "tier4_two_step_unordered_pair": {
                "condition": "pass iff pi^2({i,j})=={i,j}",
                "twin_split": split_count(stats["tier4"]["twin"]),
                "strict_all_harmless": split_count(stats["tier4"]["strict"]),
            },
        },
        "part_c_deadline_synthesis": {
            "compass_example": {
                "history_requests": c_cells,
                "requests": sorted(c_goals),
                "faults": cinfo["faults"],
                "optimal_depth": cinfo["depth"],
                "lexicographic_first": cinfo["lex_first"],
                "lexicographic_first_coverage": cinfo["lex_first_coverage"],
                "deadline_first": cinfo.get("deadline_first"),
                "deadline_first_coverage": cinfo.get("max_first_coverage"),
                "deadline_completion": cinfo.get("completion"),
                "example_verified": example_ok,
            },
            "sweep": {
                "profiles_evaluated": sweep_eval,
                "profiles_with_faults": sweep_faults,
                "profiles_needing_at_least_two_checks": sweep_need2,
                "profiles_gaining_first_reply_coverage_at_same_depth": sweep_gain,
                "gain_by_n": str_count(gain_by_n),
            },
        },
        "verification": {
            "direct_subgroup_profiles_checked": small_checked,
            "direct_subgroup_mismatches": small_checked - small_ok,
        },
    }
    text = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    out = HERE / "compass_wave41a_witness_guided_observations_results.json"
    out.write_text(text + "\n", encoding="ascii")
    print(text)


if __name__ == "__main__":
    main()
