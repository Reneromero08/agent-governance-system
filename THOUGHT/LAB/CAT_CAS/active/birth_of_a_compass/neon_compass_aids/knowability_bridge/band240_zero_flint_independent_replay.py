"""Wave 12 Track 2: Clean-Room Zero-Flint Independent Replay of Primon Gas Band 240
(d4e918a9e: HORIZON240 / PRIMONPRICE / PRIMONPAIR / PRIMONBUY).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Read-only load of Band 240 sealed JSON artifacts (witness240.json, match240.json,
    extend240.json, cost240.json, select240.json, verify240.json) under
    automorphic_instruments/one_digit/ (ZERO edits, ZERO flint/mpmath/scipy imports).
  - Direct answer to PRIMONPRICE-20261214091644's independent replay request on the
    6 named histories: x histories [3558, 4983, 23862, 24711, 28763] and y history [208].
VERIFICATION INPUTS:
  - Part A: Direct integer verification of all 24 explicit assignments in witness240.json
    against raw x/y boxes, Alice boxes, and scaled angular strip inequalities (T = 10^12,
    original arm slopes c_0, c_5), plus verification of all 15 K_6 clique pairs on x
    (across the 5 x histories) and all 15 K_6 clique pairs on y (inside history 208).
  - Part B: Clean-room conflict-graph reconstruction from raw links in match240.json &
    extend240.json with exact Bron-Kerbosch omega(G) and exact chromatic number chi(G)
    proving the drop: 6x6 = 36 (probes 0+5) -> 3x6 = 18 (probe 7) -> 2x6 = 12 (probes 7+6),
    plus exact isolation of the 10/31,744 mixed histories where 4x6 loses its guarantee.
  - Part C: Independent replay of conditional probe-buying across all 31,744 mixed histories
    (verifying ONLY 2 escalations [29685, 30276] -> 31,746 total probes, 31,744/31,744 safe).
  - Part D: Independent exact rational verification of Neon's hexagon formula across all 501
    rational slopes c in [-2, 3], plus SHA-256 pin verification across verify240.json,
    witness240.json, and cost240.json.
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/band240_zero_flint_independent_replay.py
"""
from __future__ import annotations

import hashlib
import json
import time
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
ONE_DIGIT = CAT_CAS / "active" / "birth_of_a_compass" / "automorphic_instruments" / "one_digit"

PERMS = list(permutations((0, 1, 2)))
PERM_IDX = {p: i for i, p in enumerate(PERMS)}
PARITY = [0, 1, 1, 0, 0, 1]  # parity of PERMS[i]
FOUR = (0, 1, 2, 3, 3, 0)
CODE_3 = (0, 1, 2, 1, 2, 0)  # original 3-symbol table (colour238.CODE) relocated to x


def xmap(p_idx: int, u_idx: int) -> int:
    """Given link permutation p = b^{-1} a and y-perm u = b, return a = b o p."""
    p = PERMS[p_idx]
    u = PERMS[u_idx]
    return PERM_IDX[tuple(u[p[i]] for i in range(3))]


def exact_max_clique(adj: List[int]) -> List[int]:
    n = len(adj)
    best: List[int] = []

    def bk(r_list: List[int], p_mask: int) -> None:
        nonlocal best
        if p_mask == 0:
            if len(r_list) > len(best):
                best = list(r_list)
            return
        if len(r_list) + p_mask.bit_count() <= len(best):
            return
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
    for i in range(len(best)):
        for j in range(i + 1, len(best)):
            assert (adj[best[i]] >> best[j]) & 1
    return best


def exact_chi(adj: List[int], clique: List[int]) -> int:
    n = len(adj)
    if n == 0:
        return 0
    omega = len(clique)
    # DSATUR upper bound first
    color = [-1] * n
    sat = [0] * n
    uncol = set(range(n))
    while uncol:
        u = max(uncol, key=lambda v: (sat[v].bit_count(), adj[v].bit_count(), -v))
        c = 0
        while (sat[u] >> c) & 1:
            c += 1
        color[u] = c
        uncol.remove(u)
        nb = adj[u]
        while nb:
            lb = nb & -nb
            w = lb.bit_length() - 1
            if w in uncol:
                sat[w] |= 1 << c
            nb ^= lb
    best_k = max(color) + 1
    if best_k == omega:
        return omega
    # Branch and bound seeded by clique
    color = [-1] * n
    sat = [0] * n
    for c_i, v in enumerate(clique):
        color[v] = c_i
        nb = adj[v]
        while nb:
            lb = nb & -nb
            sat[lb.bit_length() - 1] |= 1 << c_i
            nb ^= lb

    def dfs(rem: int, max_u: int) -> None:
        nonlocal best_k
        if max_u + 1 >= best_k:
            return
        if rem == 0:
            best_k = max_u + 1
            return
        best_v = max((v for v in range(n) if color[v] == -1), key=lambda v: (sat[v].bit_count(), adj[v].bit_count()))
        used = sat[best_v]
        for c in range(min(max_u + 2, best_k)):
            if (used >> c) & 1:
                continue
            color[best_v] = c
            changed = []
            nb = adj[best_v]
            bc = 1 << c
            while nb:
                lb = nb & -nb
                w = lb.bit_length() - 1
                if color[w] == -1 and not (sat[w] & bc):
                    sat[w] |= bc
                    changed.append(w)
                nb ^= lb
            dfs(rem - 1, max(max_u, c))
            for w in changed:
                sat[w] ^= bc
            color[best_v] = -1
            if best_k == omega:
                return

    dfs(n - omega, omega - 1)
    return best_k


def audit_part_a_six_witnesses() -> Dict[str, Any]:
    """Directly verify all 24 integer assignments across the 6 named Band 240 histories."""
    wit = json.loads((ONE_DIGIT / "witness240.json").read_text(encoding="utf-8"))
    fcast = json.loads((ONE_DIGIT / "forecast240.json").read_text(encoding="utf-8"))
    match = json.loads((ONE_DIGIT / "match240.json").read_text(encoding="utf-8"))
    mix_amb = match["records"]["mix"]["ambiguous"]

    # Read exact slopes & caps for original arm probes 0 and 5 from forecast240.json / BothSides.lean
    lean_txt = (ONE_DIGIT / "BothSides.lean").read_text(encoding="utf-8")
    defs: Dict[str, int] = {}
    for line in lean_txt.splitlines():
        for name in ("c", "d", "e", "f"):
            prefix = f"def {name} : Int := "
            if line.startswith(prefix):
                defs[name] = int(line[len(prefix):].strip())
    assert set(defs.keys()) == {"c", "d", "e", "f"}, f"Missing BothSides.lean constants: {defs}"
    T = 10 ** 12
    c0, c1, cap0, cap1 = defs["c"], defs["d"], defs["e"], defs["f"]
    assert fcast is not None

    cases = wit["cases"]
    expected_cases = [3558, 4983, 23862, 24711, 28763, 208]
    assert [cs["case"] for cs in cases] == expected_cases

    total_rows = 0
    x_pairs_covered = set()
    y_pairs_covered = set()
    case_summaries = []

    for cs in cases:
        cid = cs["case"]
        cols = cs["columns"]
        x_box, y_box, ax_box, ay_box, cent0, cent1 = cols[0], cols[1], cols[2], cols[3], cols[4], cols[5]
        rows = cs["rows"]
        sealed_links = dict(mix_amb[str(cid)]["links"])
        seen_links = set()
        a_vals = []
        b_vals = []
        for a, b, p_idx, m_idx, pts in rows:
            # Verify link permutation p = b^{-1} o a
            pa = PERMS[a]
            pb = PERMS[b]
            p_calc = tuple(pb.index(j) for j in pa)
            assert PERM_IDX[p_calc] == p_idx, f"Case {cid}: link mismatch"
            assert [b, b] in sealed_links[p_idx], f"Case {cid}: ({a},{b}) not in sealed links!"
            seen_links.add(p_idx)
            a_vals.append(a)
            b_vals.append(b)
            # Verify all 3 row points (u, v) sit strictly inside x_box, y_box, Alice ax/ay, and both strips!
            pm = PERMS[m_idx]
            for r in range(3):
                s = p_calc[r]
                u, v = pts[r]
                assert x_box[r][0] <= u <= x_box[r][1], f"Case {cid} row {r}: u out of x_box"
                assert y_box[s][0] <= v <= y_box[s][1], f"Case {cid} row {r}: v out of y_box"
                assert ax_box[pm[r]][0] <= u <= ax_box[pm[r]][1], f"Case {cid} row {r}: u out of Alice x"
                assert ay_box[pm[r]][0] <= v <= ay_box[pm[r]][1], f"Case {cid} row {r}: v out of Alice y"
                # Strip constraints: |c*u + (v - center)*T| <= cap*T (exact BothSides.lean scaled form)
                idx_strip = pa[r]
                val0 = c0 * u + (v - cent0[idx_strip]) * T
                val1 = c1 * u + (v - cent1[idx_strip]) * T
                assert -cap0 * T <= val0 <= cap0 * T, f"Strip 0 fail {cid}"
                assert -cap1 * T <= val1 <= cap1 * T, f"Strip 1 fail {cid}"
            total_rows += 1

        assert len(seen_links) == len(rows), f"Case {cid}: duplicate target links!"
        if cid != 208:
            assert len(set(b_vals)) == 1, f"Case {cid}: expected fixed y-perm b"
            for u, v in combinations(sorted(a_vals), 2):
                x_pairs_covered.add((u, v))
        else:
            assert len(set(a_vals)) == 1, f"Case 208: expected fixed x-perm a"
            for u, v in combinations(sorted(b_vals), 2):
                y_pairs_covered.add((u, v))
        case_summaries.append({
            "case": cid,
            "assignments_verified": len(rows),
            "fixed_side": "y" if cid != 208 else "x",
            "varying_perms": sorted(a_vals) if cid != 208 else sorted(b_vals),
            "distinct_targets": len(seen_links),
        })

    assert total_rows == 24
    assert len(x_pairs_covered) == 15, f"Expected all 15 K_6 x-pairs, got {len(x_pairs_covered)}"
    assert len(y_pairs_covered) == 15, f"Expected all 15 K_6 y-pairs, got {len(y_pairs_covered)}"
    return {
        "named_cases_verified": expected_cases,
        "explicit_integer_assignments_verified": f"{total_rows}/24",
        "x_k6_clique_pairs_covered_by_5_cases": f"{len(x_pairs_covered)}/15",
        "y_k6_clique_pairs_covered_by_case_208": f"{len(y_pairs_covered)}/15",
        "both_recorders_forced_to_6_symbols": True,
        "case_details": case_summaries,
    }


def audit_part_b_conflict_graphs_and_4x6_failures() -> Dict[str, Any]:
    """Independently build exact x/y conflict graphs from match240 & extend240 links and prove omega == chi."""
    match = json.loads((ONE_DIGIT / "match240.json").read_text(encoding="utf-8"))
    ext = json.loads((ONE_DIGIT / "extend240.json").read_text(encoding="utf-8"))
    cost_ref = json.loads((ONE_DIGIT / "cost240.json").read_text(encoding="utf-8"))["bounds"]

    arms: Dict[str, Dict[str, Any]] = {}
    for k, rec in match["records"].items():
        arms[k] = rec
    for k, rec in ext["records"].items():
        arms["mix_" + k] = rec

    summary: Dict[str, Any] = {}
    four_fail_cases_mix: List[int] = []

    for arm_name, rec in sorted(arms.items()):
        n_verts = 6 if rec["arm"] == "single" else 36
        x_edges = set()
        y_edges = set()

        def enc_word(w: Tuple[int, ...]) -> int:
            return 6 * w[0] + w[1] if len(w) > 1 else w[0]

        for cid_str, item in rec["ambiguous"].items():
            # Group by opposite full word (2-perm or 1-perm)
            by_y: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {}
            by_x: Dict[Tuple[int, ...], Dict[Tuple[int, ...], int]] = {}
            for p_idx, words in item["links"]:
                for u_list in words:
                    b_w = tuple(u_list)
                    a_w = tuple(xmap(p_idx, v) for v in b_w)
                    dx = by_y.setdefault(b_w, {})
                    assert dx.setdefault(a_w, p_idx) == p_idx
                    dy = by_x.setdefault(a_w, {})
                    assert dy.setdefault(b_w, p_idx) == p_idx
            for d in by_y.values():
                for w1, w2 in combinations(sorted(d), 2):
                    assert d[w1] != d[w2]
                    u, v = enc_word(w1), enc_word(w2)
                    x_edges.add((min(u, v), max(u, v)))
            for d in by_x.values():
                for w1, w2 in combinations(sorted(d), 2):
                    assert d[w1] != d[w2]
                    u, v = enc_word(w1), enc_word(w2)
                    y_edges.add((min(u, v), max(u, v)))

            # Track exact 4x6 failures on mixed original probes 0+5
            if arm_name == "mix":
                bins: Dict[Tuple[int, int], int] = {}
                ok4 = True
                for p_idx, words in item["links"]:
                    for u_list in words:
                        u0 = u_list[0]
                        key = (FOUR[xmap(p_idx, u0)], u0)
                        if bins.setdefault(key, p_idx) != p_idx:
                            ok4 = False
                if not ok4:
                    four_fail_cases_mix.append(int(cid_str))

        adj_x = [0] * n_verts
        for u, v in x_edges:
            adj_x[u] |= 1 << v
            adj_x[v] |= 1 << u
        adj_y = [0] * n_verts
        for u, v in y_edges:
            adj_y[u] |= 1 << v
            adj_y[v] |= 1 << u

        cl_x = exact_max_clique(adj_x)
        chi_x = exact_chi(adj_x, cl_x)
        cl_y = exact_max_clique(adj_y)
        chi_y = exact_chi(adj_y, cl_y)

        # Check joint first-perm encoders (parity=2, CODE_3=3, FOUR=4, full=6)
        def joint_ok(rule: Tuple[int, ...]) -> bool:
            for item in rec["ambiguous"].values():
                bins = {}
                for p_idx, words in item["links"]:
                    for u_list in words:
                        u0 = u_list[0]
                        key = (rule[xmap(p_idx, u0)], u0)
                        if bins.setdefault(key, p_idx) != p_idx:
                            return False
            return True

        parity_ok = joint_ok(tuple(PARITY))
        code3_ok = joint_ok(CODE_3)
        four_ok = joint_ok(FOUR)
        full_ok = joint_ok(tuple(range(6)))
        assert full_ok
        min_first_x = 2 if parity_ok else (3 if code3_ok else (4 if four_ok else 6))

        ref = cost_ref[arm_name]
        assert len(cl_x) == ref["x"]["size"] and chi_x == ref["x"]["chi"]
        assert len(cl_y) == ref["y"]["size"] and chi_y == ref["y"]["chi"]
        assert [min_first_x, 6] == ref["upper"]

        summary[arm_name] = {
            "n_histories": rec["n"],
            "x_edges": len(x_edges),
            "x_omega": len(cl_x),
            "x_chi": chi_x,
            "y_edges": len(y_edges),
            "y_omega": len(cl_y),
            "y_chi": chi_y,
            "exact_product_lower_bound": len(cl_x) * len(cl_y),
            "verified_joint_upper_bound": [min_first_x, 6],
            "product_upper_bound": min_first_x * 6,
            "matches_cost240_exact": True,
        }

    four_fail_cases_mix.sort()
    assert len(four_fail_cases_mix) == 10, f"Expected 10 4x6 failures on mix, got {len(four_fail_cases_mix)}"
    return {
        "arms": summary,
        "mix_probes_0_5_4x6_lost_guarantees_count": len(four_fail_cases_mix),
        "mix_probes_0_5_4x6_lost_guarantee_ids": four_fail_cases_mix,
        "probe_choice_cost_drop_verified": "36 (probes 0+5) -> 18 (probe 7) -> 12 (probes 7+6)",
    }


def audit_part_c_conditional_probe_buying() -> Dict[str, Any]:
    """Independently replay select240 conditional probe-7 -> probe-6 escalation on all 31,744 mixed histories."""
    ext = json.loads((ONE_DIGIT / "extend240.json").read_text(encoding="utf-8"))
    sel_ref = json.loads((ONE_DIGIT / "select240.json").read_text(encoding="utf-8"))["groups"]["mixed"]

    single = ext["records"]["single"]["ambiguous"]
    pair = ext["records"]["wide"]["ambiguous"]
    n_total = ext["records"]["single"]["n"]
    assert n_total == 31744

    escalated_ids: List[int] = []
    unresolved_after_buy = 0

    for cid_str, item in single.items():
        # Group possible links by (parity(a_1), b_1) on probe 7 alone
        groups: Dict[Tuple[int, int], set] = {}
        for p_idx, words in item["links"]:
            for u_list in words:
                u0 = u_list[0]
                key = (PARITY[xmap(p_idx, u0)], u0)
                groups.setdefault(key, set()).add(p_idx)
        if any(len(ps) > 1 for ps in groups.values()):
            escalated_ids.append(int(cid_str))
            # Check probe 7 + probe 6 combined resolves EVERY group uniquely
            p_item = pair.get(cid_str)
            if p_item is not None:
                p_groups: Dict[Tuple[int, int], set] = {}
                for p_idx, words in p_item["links"]:
                    for u_list in words:
                        u0 = u_list[0]
                        key = (PARITY[xmap(p_idx, u0)], u0)
                        p_groups.setdefault(key, set()).add(p_idx)
                if any(len(ps) > 1 for ps in p_groups.values()):
                    unresolved_after_buy += 1

    escalated_ids.sort()
    assert escalated_ids == [29685, 30276], f"Unexpected escalations: {escalated_ids}"
    assert unresolved_after_buy == 0
    total_probes = n_total + len(escalated_ids)
    assert total_probes == sel_ref["probes"] == 31746
    return {
        "mixed_histories": n_total,
        "escalations_triggered": escalated_ids,
        "total_probe_lists_bought": total_probes,
        "unresolved_after_escalation": unresolved_after_buy,
        "guaranteed_after_escalation": f"{n_total}/{n_total}",
    }


def audit_part_d_hexagon_and_digests() -> Dict[str, Any]:
    """Independently check all 501 rational hexagon slopes + SHA-256 pins in witness240, cost240, verify240."""
    cost_j = json.loads((ONE_DIGIT / "cost240.json").read_text(encoding="utf-8"))
    wit_j = json.loads((ONE_DIGIT / "witness240.json").read_text(encoding="utf-8"))
    ver_j = json.loads((ONE_DIGIT / "verify240.json").read_text(encoding="utf-8"))

    # 1. Exact rational bottleneck check for all 501 slopes c = j/100, j in -200..300
    y0 = (1, 2, 0)
    rot = (2, 0, 1)
    swaps = ((2, 1, 0), (0, 2, 1), (1, 0, 2))

    def bn(c: Fraction, other: Tuple[int, int, int], tagged: bool) -> Fraction:
        a = [y0[k] + c * k for k in range(3)]
        b = [other[k] + c * k for k in range(3)]
        return min(
            max(abs(a[k] - b[p[k]]) for k in range(3))
            for p in PERMS
            if (not tagged) or all(y0[k] == other[p[k]] for k in range(3))
        ) / 2

    hex_rows = cost_j["hexagon"]
    assert len(hex_rows) == 501
    for j, row in zip(range(-200, 301), hex_rows, strict=True):
        c = Fraction(j, 100)
        d_un = bn(c, rot, False)
        d_tg = bn(c, rot, True)
        s_un = min(bn(c, sw, False) for sw in swaps)
        s_tg = min(bn(c, sw, True) for sw in swaps)
        assert d_un == min(abs(c), abs(c - 1), Fraction(1))
        assert d_tg == abs(c)
        assert s_un == min(abs(c), Fraction(1)) / 2
        assert s_tg == abs(c) / 2
        assert row == [str(c), str(d_un), str(d_tg), str(s_un), str(s_tg)]

    # 2. Verify every pinned file SHA-256 across witness240.json, cost240.json, and verify240.json Lean files
    checked = 0
    mismatches = 0
    for src_name, expected in {**wit_j["inputs"], **cost_j["inputs"]}.items():
        got = hashlib.sha256((ONE_DIGIT / src_name).read_bytes()).hexdigest()
        checked += 1
        if got != expected:
            mismatches += 1
    for lean_mod, info in ver_j["law"].items():
        got = hashlib.sha256((ONE_DIGIT / f"{lean_mod}.lean").read_bytes()).hexdigest()
        checked += 1
        if got != info["sha256"]:
            mismatches += 1
        assert info["status"] == "lean_kernel_verified"

    assert mismatches == 0
    return {
        "hexagon_501_rational_slopes_exact": "501/501",
        "pinned_digests_verified": f"{checked}/{checked}",
        "lean_modules_kernel_verified": sorted(ver_j["law"].keys()),
        "mismatches": mismatches,
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=== Wave 12 Track 2: Clean-Room Zero-Flint Independent Replay of Primon Band 240 (d4e918a9e) ===", flush=True)
    part_a = audit_part_a_six_witnesses()
    print(
        f"  Part A (6 Named Histories): assignments={part_a['explicit_integer_assignments_verified']}, "
        f"x_K6_pairs={part_a['x_k6_clique_pairs_covered_by_5_cases']}, "
        f"y_K6_pairs={part_a['y_k6_clique_pairs_covered_by_case_208']}",
        flush=True,
    )
    part_b = audit_part_b_conflict_graphs_and_4x6_failures()
    print(
        f"  Part B (Conflict Graphs): 4x6_mix_lost={part_b['mix_probes_0_5_4x6_lost_guarantees_count']} "
        f"| drop={part_b['probe_choice_cost_drop_verified']}",
        flush=True,
    )
    part_c = audit_part_c_conditional_probe_buying()
    print(
        f"  Part C (Conditional Buy): escalations={part_c['escalations_triggered']} "
        f"-> {part_c['total_probe_lists_bought']} probes, safe={part_c['guaranteed_after_escalation']}",
        flush=True,
    )
    part_d = audit_part_d_hexagon_and_digests()
    print(
        f"  Part D (Hexagon & Digests): slopes={part_d['hexagon_501_rational_slopes_exact']}, "
        f"digests={part_d['pinned_digests_verified']}, lean={part_d['lean_modules_kernel_verified']}",
        flush=True,
    )

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "benchmark": "band240_zero_flint_independent_replay",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_six_named_witnesses": part_a,
        "part_b_exact_conflict_graphs": part_b,
        "part_c_conditional_probe_buying": part_c,
        "part_d_hexagon_and_digests": part_d,
    }
    out_path = HERE / "band240_zero_flint_independent_replay_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
