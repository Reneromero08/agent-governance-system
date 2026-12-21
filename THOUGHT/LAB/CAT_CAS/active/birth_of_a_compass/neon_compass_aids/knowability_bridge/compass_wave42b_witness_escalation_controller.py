"""Wave 42B closed-loop witness-guided operator escalation controller.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave42b_witness_escalation_controller.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Closed-loop witness-guided operator escalation controller across all 1,155 Compass audit profiles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation closed-loop operator selection and cost-schedule audit
Research-Gate: diagnostic closed-loop witness-guided operator escalation across 1,155 audit profiles
"""
from collections import Counter
from itertools import combinations
from math import factorial, prod
from pathlib import Path
import json, sys  # no assert-based control flow; -O invariant output

HERE = Path(__file__).resolve().parent
REPORTS = Path(__file__).resolve().parents[2] / "knowability_reports"
if str(REPORTS) not in sys.path:
    sys.path.insert(0, str(REPORTS))
from challenge import challenge
from check_challenge import case, profiles
from compass_wave41a_witness_guided_observations import (fixed_points, group_worlds,
    invariant_set, pair_ok, pair_sig, separates, subset_pass, twin_maps)

COST_SCHEDULES = {"linear": (1, 2, 3, 4), "mild": (1, 1.5, 2, 3), "steep": (1, 2, 4, 8)}
SCHED_HALVES = {s: tuple(int(2 * x) for x in v) for s, v in COST_SCHEDULES.items()}
TIER_COST_INDEX = {"tier1a_kset": 1, "tier2_ordered_pair": 2, "tier3_singleton": 3}
TIER_ORDER = {"tier1a_kset": 0, "tier2_ordered_pair": 1, "tier3_singleton": 2}
STRATS = ("witness_escalation_controller", "static_tier0_only", "static_always_singleton",
          "static_always_ordered_pair_fallback_singleton", "static_pair_plus_singleton_fallback")

def safe_pairs(cells, goals, n):
    fp = fixed_points(cells, goals)
    safe = {tuple(sorted(p)) for p in combinations(fp, 2)}
    for c in cells:
        u = [v for v in c if v not in goals]
        if len(u) == 2: safe.add(tuple(sorted(u)))
    return [p for p in combinations(range(n), 2) if p in safe]

def pair_masks(B, safe):
    bufs = [bytearray((len(B) + 7) // 8) for _ in safe]
    for i, p in enumerate(B):
        idx, bit = i >> 3, 1 << (i & 7)
        for j, (a, b) in enumerate(safe):
            if not pair_ok(p, a, b): bufs[j][idx] |= bit
    return [int.from_bytes(x, "little") for x in bufs]

def tier0_plan(cells, goals, n, B):
    if not B: return {"q": 0, "lex_cov": 0, "max_cov": 0, "gain": False}
    safe = safe_pairs(cells, goals, n)
    if not safe: return None
    masks = pair_masks(B, safe)
    fmask = (1 << len(B)) - 1
    union = 0
    for m in masks: union |= m
    if union != fmask: return None
    uniq = list({m for m in masks if m})
    maxi = [m for m in uniq if not any(m != o and (m | o) == o for o in uniq)]
    memo = {}
    def can(rem, depth):
        if not rem: return True
        if depth <= 0: return False
        if depth == 1: return any((m & rem) == rem for m in maxi)
        key = (rem, depth)
        if key not in memo:
            bit = rem & -rem
            memo[key] = any(m & bit and can(rem & ~m, depth - 1) for m in maxi)
        return memo[key]
    d = 1
    while d <= len(maxi) and not can(fmask, d): d += 1
    if d > len(maxi): return None
    elig = [i for i, m in enumerate(masks) if m and can(fmask & ~m, d - 1)]
    if not elig: return None
    lc = masks[elig[0]].bit_count()
    mc = max(masks[i].bit_count() for i in elig)
    di = next(i for i in elig if masks[i].bit_count() == mc)
    return {"q": d, "lex_first": list(safe[elig[0]]), "deadline_first": list(safe[di]),
            "lex_cov": lc, "max_cov": mc, "gain": mc > lc}

def anchors_ok(anchors, cells, goals):
    for c in cells:
        rem = [v for v in c if v not in anchors]
        if len(rem) >= 2 and any(g in goals for g in rem): return False
    return True

def singleton_family(cells, goals):
    fx = sorted(fixed_points(cells, goals))
    for sz in range(1, len(fx) + 1):
        for fam in combinations(fx, sz):
            if anchors_ok(set(fam), cells, goals): return tuple(fam)
    return None

def tier2_family(F, fam):
    if fam is None or len(F) < 2: return None
    A, h = list(fam), len(fam)
    if h == 1:
        return (tuple(sorted((A[0], next(v for v in F if v != A[0])))),)
    out = [tuple(sorted((A[i], A[i + 1]))) for i in range(0, h - 1, 2)]
    if h % 2:
        out.append(tuple(sorted((A[-1], next(v for v in F if v != A[-1])))))
    return tuple(out)

def min_mask_cover(cands, full):
    ds = {}
    for m, p in cands:
        if m: ds.setdefault(m, p)
    items = [(m, p) for m, p in ds.items()
             if not any(m != o and (m | o) == o for o in ds)]
    u = 0
    for m, _ in items: u |= m
    if u != full: return None
    by_bit = {}
    for i, (m, _) in enumerate(items):
        for b in range(full.bit_length()):
            if m & (1 << b): by_bit.setdefault(1 << b, []).append(i)
    for ids in by_bit.values():
        ids.sort(key=lambda i: (-items[i][0].bit_count(), tuple(sorted(items[i][1]))))
    memo = {0: ()}
    def solve(rem):
        if rem in memo: return memo[rem]
        best = None
        for i in by_bit.get(rem & -rem, ()):
            sub = solve(rem & ~items[i][0])
            if sub is not None:
                cand = (i,) + sub
                if best is None or (len(cand), cand) < (len(best), best): best = cand
        memo[rem] = best
        return best
    r = solve(full)
    return None if r is None else tuple(items[i][1] for i in r)

def tier1a_family(cells, goals, n):
    fpairs = [(v, w) for c in cells for v, w in combinations(c, 2)
              if v in goals or w in goals]
    if not fpairs: return None
    full, cands = (1 << len(fpairs)) - 1, []
    for k in range(3, n - 1):
        for cb in combinations(range(n), k):
            S = frozenset(cb)
            if not invariant_set(S, cells, goals): continue
            mask = 0
            for i, (v, w) in enumerate(fpairs):
                if (v in S) != (w in S): mask |= 1 << i
            if mask: cands.append((mask, S))
    return min_mask_cover(cands, full)

def algebraic_ok(tier, fam, cells, goals, n):
    if not fam: return False
    if tier == "tier1a_kset":
        return all(3 <= len(S) <= n - 2 and invariant_set(S, cells, goals)
                   for S in fam) and separates(list(fam), cells, goals)
    fx = fixed_points(cells, goals)
    if tier == "tier2_ordered_pair":
        anchors = set()
        for u, v in fam:
            if u == v or u not in fx or v not in fx: return False
            anchors.update((u, v))
    else:
        anchors = set(fam)
        if not anchors.issubset(fx): return False
    return anchors_ok(anchors, cells, goals)

def plan_pass_all(tier, fam, p):
    if tier == "tier1a_kset": return all(subset_pass(p, S) for S in fam)
    if tier == "tier2_ordered_pair": return all(p[u] == u and p[v] == v for u, v in fam)
    return all(p[u] == u for u in fam)

def fmt_cost(h): return h // 2 if h % 2 == 0 else h / 2
def pct(save, base): return None if base == 0 else round(100.0 * save / base, 6)
def stat_out(d):
    return {"solved": d["solved"], "refusals": d["refusals"], "checks": d["checks"],
            "cost": fmt_cost(d["cost2"])}

def main():
    total = challenge_ref = mismatch = fault_free_count = 0
    tier0_solved = tier0_refused = tier0_fault_solved = 0
    lex_sum = deadline_sum = gain_sum = gain_profiles = 0
    witness_ok = witness_bad = small_ref = large_ref = 0
    by_n, ref_by_n, ref_feas, ref_qsum = Counter(), Counter(), Counter(), Counter()
    stats = {s: {name: {"all": {"solved": 0, "refusals": 0, "checks": 0, "cost2": 0},
                        "ref": {"solved": 0, "refusals": 0, "checks": 0, "cost2": 0}}
                 for name in STRATS} for s in SCHED_HALVES}
    ctrl_tiers = {s: Counter() for s in SCHED_HALVES}
    direct = {s: {"profiles": 0, "harmless_checked": 0, "harmful_checked": 0,
                  "false_alarms": 0, "missed_faults": 0} for s in SCHED_HALVES}
    proof_ok, proof_bad = Counter(), Counter()
    for n in range(3, 9):
        for profile in profiles(n):
            total += 1; by_n[str(n)] += 1
            cells, goals, history = case(profile, None)
            _, _, strong = challenge(range(n), history, goals)
            chal_ref = strong is None
            if chal_ref: challenge_ref += 1
            fault_free = not any(len(c) > 1 and any(v in goals for v in c) for c in cells)
            if fault_free:
                fault_free_count += 1; q0 = 0
                q0plan = {"q": 0, "lex_cov": 0, "max_cov": 0, "gain": False}
            else:
                B = [p for p in group_worlds(cells) if any(p[g] != g for g in goals)]
                q0plan = tier0_plan(cells, goals, n, B)
                q0 = None if q0plan is None else q0plan["q"]
            tier0_ref = q0 is None
            if tier0_ref != chal_ref: mismatch += 1
            if tier0_ref:
                tier0_refused += 1; ref_by_n[str(n)] += 1
            else:
                tier0_solved += 1
                if q0 > 0:
                    tier0_fault_solved += 1
                    lex_sum += q0plan["lex_cov"]; deadline_sum += q0plan["max_cov"]
                    gain_sum += q0plan["max_cov"] - q0plan["lex_cov"]
                    gain_profiles += int(q0plan["gain"])
            if fault_free:
                fam_single, q_single, q_ord, ord_idx = (), 0, 0, 2
            else:
                fam_single = singleton_family(cells, goals); q_single = len(fam_single)
                F = sorted(fixed_points(cells, goals))
                q_ord, ord_idx = ((q_single + 1) // 2, 2) if len(F) >= 2 else (q_single, 3)
            tiers = {}
            if tier0_ref:
                fam3 = tuple(fam_single); F = sorted(fixed_points(cells, goals))
                fam2 = tier2_family(F, fam3); fam1 = tier1a_family(cells, goals, n)
                tiers = {"tier3_singleton": (len(fam3), fam3)}
                if fam2 is not None: tiers["tier2_ordered_pair"] = (len(fam2), fam2)
                if fam1 is not None: tiers["tier1a_kset"] = (len(fam1), fam1)
                for t, (q, _) in tiers.items():
                    ref_feas[t] += 1; ref_qsum[t] += q
                p0, p1, _ = twin_maps(cells, goals)
                pairs = list(combinations(range(n), 2))
                ok = (all(p0[g] == g for g in goals) and any(p1[g] != g for g in goals)
                      and pair_sig(p0, pairs) == pair_sig(p1, pairs)
                      and all({p[v] for v in c} == set(c) for p in (p0, p1) for c in cells))
                if ok: witness_ok += 1
                else: witness_bad += 1
                gsize = prod(factorial(len(c)) for c in cells)
                if gsize <= 5040:
                    small_ref += 1
                    worlds = list(group_worlds(cells))
                    classified = [(p, all(p[g] == g for g in goals)) for p in worlds]
                    hcount = sum(1 for _, h in classified if h); bcount = len(classified) - hcount
                else: large_ref += 1
            for s, vec in SCHED_HALVES.items():
                if tier0_ref:
                    best = min((q * vec[TIER_COST_INDEX[t]], TIER_ORDER[t], t, q, f,
                                TIER_COST_INDEX[t]) for t, (q, f) in tiers.items())
                    _, _, ctrl_tier, ctrl_q, ctrl_fam, ctrl_ci = best
                else:
                    ctrl_tier, ctrl_q, ctrl_fam, ctrl_ci = "tier0_pair", q0, None, 0
                ctrl_tiers[s][ctrl_tier] += 1
                outcomes = {STRATS[0]: (ctrl_q, ctrl_ci), STRATS[1]: (q0, 0),
                            STRATS[2]: (q_single, 3), STRATS[3]: (q_ord, ord_idx),
                            STRATS[4]: (q0, 0) if q0 is not None else (q_single, 3)}
                for name, (q, ci) in outcomes.items():
                    for sc in (("all", "ref") if tier0_ref else ("all",)):
                        d = stats[s][name][sc]
                        if q is None: d["refusals"] += 1
                        else: d["solved"] += 1; d["checks"] += q; d["cost2"] += q * vec[ci]
                if not tier0_ref: continue
                if algebraic_ok(ctrl_tier, ctrl_fam, cells, goals, n): proof_ok[s] += 1
                else: proof_bad[s] += 1
                if gsize <= 5040:
                    ds = direct[s]; ds["profiles"] += 1
                    ds["harmless_checked"] += hcount; ds["harmful_checked"] += bcount
                    for p, harmless in classified:
                        passed = plan_pass_all(ctrl_tier, ctrl_fam, p)
                        if harmless and not passed: ds["false_alarms"] += 1
                        elif not harmless and passed: ds["missed_faults"] += 1
    fallback = "static_pair_plus_singleton_fallback"
    ctrl = {s: {k: stat_out(stats[s][STRATS[0]][k]) for k in ("all", "ref")} for s in SCHED_HALVES}
    bl = {name: {k: {s: stat_out(stats[s][name][k]) for s in SCHED_HALVES}
                 for k in ("all", "ref")} for name in STRATS[1:]}
    head = {s: {name: {
        "all_controller_minus_baseline": fmt_cost(stats[s][STRATS[0]]["all"]["cost2"] - stats[s][name]["all"]["cost2"]),
        "ref_controller_minus_baseline": fmt_cost(stats[s][STRATS[0]]["ref"]["cost2"] - stats[s][name]["ref"]["cost2"]),
        "all_baseline_refusals": stats[s][name]["all"]["refusals"],
        "ref_baseline_refusals": stats[s][name]["ref"]["refusals"]}
        for name in STRATS[1:]} for s in SCHED_HALVES}
    comp = {}
    for s in SCHED_HALVES:
        ca, cr = stats[s][STRATS[0]]["all"], stats[s][STRATS[0]]["ref"]
        fa, fr = stats[s][fallback]["all"], stats[s][fallback]["ref"]
        sa, sr = fa["cost2"] - ca["cost2"], fr["cost2"] - cr["cost2"]
        comp[s] = {"controller_all_1155_cost": fmt_cost(ca["cost2"]), "fallback_all_1155_cost": fmt_cost(fa["cost2"]),
                   "controller_44_cost": fmt_cost(cr["cost2"]), "fallback_44_cost": fmt_cost(fr["cost2"]),
                   "savings_all_1155": fmt_cost(sa), "savings_all_1155_percent": pct(sa, fa["cost2"]),
                   "savings_44": fmt_cost(sr), "savings_44_percent": pct(sr, fr["cost2"]),
                   "beats_all_1155": sa > 0, "beats_44": sr > 0, "beats_every_scope": sa > 0 and sr > 0,
                   "never_worse_every_scope": sa >= 0 and sr >= 0}
    body = {
        "research_gate": "diagnostic closed-loop witness-guided operator escalation across 1,155 audit profiles",
        "cost_schedules": {s: {"pair": v[0], "kset": v[1], "ordered_pair": v[2], "singleton": v[3]} for s, v in COST_SCHEDULES.items()},
        "controller": {
            "name": "closed_loop_witness_escalation_controller", "profiles_total": total,
            "profiles_by_n": {str(n): by_n[str(n)] for n in range(3, 9)},
            "tier0_solved_profiles": tier0_solved, "tier0_refusal_profiles": tier0_refused,
            "fault_free_zero_cost_profiles": fault_free_count, "tier0_fault_bearing_solved_profiles": tier0_fault_solved,
            "tier0_refusals_by_n": {str(n): ref_by_n[str(n)] for n in range(3, 9)}, "tier0_matches_challenge_refusals": mismatch == 0,
            "witness_pairs_verified": witness_ok, "witness_pair_failures": witness_bad, "refusal_tier_feasibility": {t: ref_feas[t] for t in TIER_ORDER},
            "refusal_tier_minimal_checks_sum": {t: ref_qsum[t] for t in TIER_ORDER}, "tier_deployments_by_schedule": {s: dict(ctrl_tiers[s]) for s in SCHED_HALVES},
            "by_schedule": ctrl, "zero_refusals": all(stats[s][STRATS[0]]["all"]["refusals"] == 0 for s in SCHED_HALVES)},
        "static_baselines": bl,
        "tier0_tie_breaking": {
            "fault_bearing_solved_profiles": tier0_fault_solved, "lexicographic_first_reply_coverage_total": lex_sum,
            "deadline_optimal_first_reply_coverage_total": deadline_sum, "first_reply_coverage_gain_total": gain_sum,
            "profiles_gaining_first_reply_coverage": gain_profiles, "deadline_optimal_beats_lexicographic_total": deadline_sum > lex_sum},
        "head_to_head_controller_minus_baseline": head,
        "comparison_vs_strongest_fallback": {
            "fallback": fallback, "by_schedule": comp,
            "beats_on_every_cost_schedule": all(comp[s]["beats_every_scope"] for s in SCHED_HALVES),
            "never_worse_on_every_cost_schedule": all(comp[s]["never_worse_every_scope"] for s in SCHED_HALVES)},
        "verification": {
            "direct_full_subgroup_enumeration": {
                "world_limit": 5040, "small_refusal_profiles_checked": small_ref, "large_refusal_profiles_not_enumerated": large_ref,
                "by_schedule": direct, "total_false_alarms": sum(v["false_alarms"] for v in direct.values()),
                "total_missed_faults": sum(v["missed_faults"] for v in direct.values()),
                "all_small_profiles_clean": all(v["profiles"] == small_ref and v["false_alarms"] == 0 and v["missed_faults"] == 0 for v in direct.values())},
            "algebraic_proof": {
                "refusal_profiles": tier0_refused, "by_schedule": {s: {"proven": proof_ok[s], "failures": proof_bad[s]} for s in SCHED_HALVES},
                "all_44_proven_every_schedule": all(proof_ok[s] == tier0_refused and proof_bad[s] == 0 for s in SCHED_HALVES)},
            "witness_pair_verification": {"verified": witness_ok, "failures": witness_bad}},
        "expected_checks": {
            "total_1155": total == 1155, "tier0_solved_1111": tier0_solved == 1111, "tier0_refusals_44": tier0_refused == 44,
            "challenge_refusals_44": challenge_ref == 44, "refusal_sets_match": mismatch == 0, "fault_free_180": fault_free_count == 180,
            "small_refusals_42": small_ref == 42, "witness_44": witness_ok == 44 and witness_bad == 0,
            "direct_clean": sum(v["false_alarms"] + v["missed_faults"] for v in direct.values()) == 0,
            "algebraic_44": all(proof_ok[s] == tier0_refused and proof_bad[s] == 0 for s in SCHED_HALVES)},
    }
    body["all_expected_checks_passed"] = all(body["expected_checks"].values())
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    out = HERE / "compass_wave42b_witness_escalation_controller_results.json"
    out.write_text(text + "\n", encoding="ascii")
    print(text)

if __name__ == "__main__":
    main()
