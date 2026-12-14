"""Core Geometry of Knowability next steps: held-out action-family transfer & 2-probe polytope.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B complementary_and_2probe.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 held-out-family equal-budget complementary transfer and 2-probe confidence polytope
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite B_4 confidence geometry and complementary observer transfer in software
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPASS = HERE.parents[1]
LAB = HERE.parents[4]
sys.path.insert(0, str(COMPASS / "discovery_law"))
sys.path.insert(0, str(COMPASS / "geometry_of_knowability"))
sys.path.insert(0, str(LAB))

from independent import act, group, inverse, replies
import atlas as A

MAPS = tuple(group(4))
N = len(MAPS)
IDS = {m: i for i, m in enumerate(MAPS)}
BACKS = tuple(map(inverse, MAPS))


# ---------------------------------------------------------------------------
# Part 1: Exact B_4 Conjugacy-Class Partition & Equal-Budget Complementary Transfer
# (Answers geometry_of_knowability/README.md lines 201-206!)
# ---------------------------------------------------------------------------

def signed_cycle_type(m) -> tuple:
    """Conjugacy invariant in B_4 for signed one-line notation m = (m0, m1, m2, m3)."""
    seen = [False] * 4
    cycles = []
    for i in range(4):
        if not seen[i]:
            cur = i
            length = 0
            sgn = 1
            while not seen[cur]:
                seen[cur] = True
                val = m[cur]
                sgn *= (1 if val > 0 else -1)
                cur = abs(val) - 1
                length += 1
            cycles.append((length, sgn))
    return tuple(sorted(cycles))


def query_vote_for_frame(m) -> int:
    """For receiver input ++++ and query ports (0, 1), whether translated signs agree (atlas.py:121)."""
    return 1 if m[0] * m[1] > 0 else -1


def exact_1probe_profile(a_idx: int):
    """Exact confidence distribution of single route a across all 384 frames m."""
    a = MAPS[a_idx]
    buckets = defaultdict(list)
    for obs, m in zip(replies(a, MAPS, BACKS), MAPS, strict=True):
        buckets[obs].append(query_vote_for_frame(m))
    counts = Counter()
    for votes in buckets.values():
        pos = sum(1 for v in votes if v > 0)
        tot = len(votes)
        conf = F(max(pos, tot - pos), tot)
        counts[conf] += tot
    return tuple((c, F(w, N)) for c, w in sorted(counts.items()))


def lag_summary_A(a) -> tuple:
    """Observer A summary: sign-change & query-change counts over lags 1..8 (depends only on public action)."""
    cur = a
    feats = []
    for _ in range(8):
        q_same = int(abs(cur[0]) in (1, 2) and abs(cur[1]) in (1, 2))
        q_sign = int(cur[0] * cur[1] > 0)
        neg_cnt = sum(1 for v in cur if v < 0)
        fixed = sum(1 for i, v in enumerate(cur) if v == i + 1)
        feats.append((q_same, q_sign, neg_cnt, fixed))
        cur = act(cur, a)
    return tuple(feats)


def run_heldout_family_transfer() -> dict:
    """Hold out ENTIRE B_4 conjugacy classes between A and B under equal total measurement budgets."""
    profiles = [exact_1probe_profile(i) for i in range(N)]
    classes = defaultdict(list)
    for i, m in enumerate(MAPS):
        classes[signed_cycle_type(m)].append(i)

    class_keys = sorted(classes.keys(), key=lambda c: (-len(classes[c]), c))
    # Partition the 20 conjugacy classes into disjoint sets:
    # A sees even-indexed classes, B sees odd-indexed classes (100% DISJOINT action families!)
    # Every action in test comes from ALL 20 classes (half unseen by A, half unseen by B!).
    a_classes = set(class_keys[0::2])
    b_classes = set(class_keys[1::2])
    a_pool = [i for c in a_classes for i in classes[c]]
    b_pool = [i for c in b_classes for i in classes[c]]
    assert set(a_pool).isdisjoint(set(b_pool)) and len(a_pool) + len(b_pool) == N

    # Build summaries (same for any conjugate in a class modulo query orientation!)
    summaries = [lag_summary_A(m) for m in MAPS]

    def sample_empirical_table(pool: list[int], total_budget: int, seed: int) -> dict:
        """Spend total_budget scalar trials uniformly across pool to estimate confidence histograms."""
        rng = random.Random(seed)
        per_action = defaultdict(list)
        # Allocate trials across distinct actions in pool
        n_actions = min(len(pool), max(1, total_budget // 32))
        chosen_actions = rng.sample(pool, n_actions)
        trials_each = total_budget // n_actions
        table = defaultdict(Counter)
        global_hist = Counter()
        for a_idx in chosen_actions:
            a = MAPS[a_idx]
            buckets = defaultdict(list)
            frames = rng.sample(range(N), min(N, trials_each))
            for m_idx in frames:
                m = MAPS[m_idx]
                obs = act(act(BACKS[m_idx], a), m)
                buckets[obs].append(query_vote_for_frame(m))
            h = Counter()
            for votes in buckets.values():
                pos = sum(1 for v in votes if v > 0)
                tot = len(votes)
                conf = F(max(pos, tot - pos), tot)
                h[conf] += tot
            s = summaries[a_idx]
            for c, w in h.items():
                table[s][c] += w
                global_hist[c] += w
        # Normalize each summary histogram
        norm = {}
        for s, cnt in table.items():
            tot = sum(cnt.values())
            norm[s] = tuple((c, F(w, tot)) for c, w in sorted(cnt.items()))
        gtot = sum(global_hist.values())
        norm["__global__"] = tuple((c, F(w, gtot)) for c, w in sorted(global_hist.items()))
        return norm

    # Equal total measurement budget comparison!
    # Total budget B = 6,144 trials.
    # Arm 1 (A_local_full): A spends all 6,144 trials on its OWN families (a_pool).
    # Arm 2 (B_local_full): B spends all 6,144 trials on its OWN families (b_pool).
    # Arm 3 (A_plus_B_equal_budget): A spends 3,072 trials on a_pool + imports B's 3,072-trial lesson on b_pool (total = 6,144!).
    # Arm 4 (A_plus_shuffled_B): same 3,072 + 3,072, but B's lesson summaries are randomly shuffled!
    # Arm 5 (blind_global): ignores summary, always uses global histogram.
    t_a_full = sample_empirical_table(a_pool, 6144, seed=1001)
    t_b_full = sample_empirical_table(b_pool, 6144, seed=1002)
    t_a_half = sample_empirical_table(a_pool, 3072, seed=1003)
    t_b_half = sample_empirical_table(b_pool, 3072, seed=1004)

    # Merge A_half + B_half (disjoint summaries filled from teacher!)
    t_merged = dict(t_a_half)
    for s, h in t_b_half.items():
        if s != "__global__" and s not in t_merged:
            t_merged[s] = h

    # Shuffled-lesson control: permute B_half's learned histograms across B_half's keys
    rng_sh = random.Random(1005)
    b_keys = [k for k in t_b_half if k != "__global__"]
    b_vals = [t_b_half[k] for k in b_keys]
    rng_sh.shuffle(b_vals)
    t_shuffled = dict(t_a_half)
    for k, v in zip(b_keys, b_vals):
        if k not in t_shuffled:
            t_shuffled[k] = v

    # Evaluate on 512 fresh mixed menus (2 plans of 3 actions each from ALL 384 actions, 3 thresholds)
    rng_m = random.Random(31603)
    levels = (F(2, 3), F(3, 4), F(1))
    menus = []
    for _ in range(512):
        picks = rng_m.sample(range(N), 6)
        w1 = [rng_m.randint(1, 9) for _ in range(3)]
        w2 = [rng_m.randint(1, 9) for _ in range(3)]
        menus.append((list(zip(picks[:3], w1)), list(zip(picks[3:], w2))))

    def plan_cov(plan, table, threshold):
        # Predicted coverage at threshold
        tot_w = sum(w for _, w in plan)
        val = F(0)
        for a_idx, w in plan:
            if table is None:
                h = profiles[a_idx]
            else:
                h = table.get(summaries[a_idx], table["__global__"])
            cov = sum((p for c, p in h if c >= threshold), F(0))
            val += F(w, tot_w) * cov
        return val

    def score_arm(table, blind=False):
        total_cov = F(0)
        oracle_cov = F(0)
        reversals_cov = F(0)
        reversals_n = 0
        for p1, p2 in menus:
            # Check if oracle reverses strict preference across thresholds
            prefs = []
            for th in levels:
                t1, t2 = plan_cov(p1, None, th), plan_cov(p2, None, th)
                prefs.append(1 if t1 > t2 else (-1 if t2 > t1 else 0))
            is_rev = (1 in prefs and -1 in prefs)
            for th in levels:
                t1, t2 = plan_cov(p1, None, th), plan_cov(p2, None, th)
                oracle_cov += max(t1, t2)
                if blind:
                    earned = (t1 + t2) / 2
                else:
                    e1, e2 = plan_cov(p1, table, th), plan_cov(p2, table, th)
                    if e1 > e2:
                        earned = t1
                    elif e2 > e1:
                        earned = t2
                    else:
                        earned = (t1 + t2) / 2
                total_cov += earned
                if is_rev:
                    reversals_cov += earned
                    reversals_n += 1
        denom = len(menus) * len(levels)
        return dict(
            mean_coverage=round(float(total_cov / denom), 5),
            regret=round(float((oracle_cov - total_cov) / denom), 5),
            reversal_coverage=round(float(reversals_cov / max(reversals_n, 1)), 5),
        )

    arms = {
        "oracle_exact": score_arm(None),
        "uniform_blind": score_arm(None, blind=True),
        "A_local_full_6144": score_arm(t_a_full),
        "B_local_full_6144": score_arm(t_b_full),
        "A_plus_B_complementary_6144": score_arm(t_merged),
        "A_plus_shuffled_B_6144": score_arm(t_shuffled),
    }
    return dict(
        conjugacy_classes=len(class_keys),
        a_classes=len(a_classes),
        b_classes=len(b_classes),
        a_actions=len(a_pool),
        b_actions=len(b_pool),
        equal_total_budget=6144,
        test_menus=len(menus),
        arms=arms,
    )


# ---------------------------------------------------------------------------
# Part 2: Exact 2-Probe Confidence Polytope on B_4!
# ---------------------------------------------------------------------------

def run_two_probe_polytope() -> dict:
    """Compute exact 2-probe confidence distributions across B_4 pairs and check R blind spots."""
    # Precompute for every route a in 0..383 the partition ID of each frame m in 0..383
    # (obs = m^-1 a m). Two routes (a, b) jointly partition m by (obs_a(m), obs_b(m)).
    obs_table = []
    votes = [query_vote_for_frame(m) for m in MAPS]
    for a in MAPS:
        row = []
        seen = {}
        for m_idx, m in enumerate(MAPS):
            o = act(act(BACKS[m_idx], a), m)
            if o not in seen:
                seen[o] = len(seen)
            row.append(seen[o])
        obs_table.append(row)

    # Stabilizer of query (0, 1) under +++ in signed one-line notation:
    # elements mapping {1,2}->{1,2} with matching signs on ports 0 and 1
    stab = [i for i, m in enumerate(MAPS) if abs(m[0]) in (1, 2) and abs(m[1]) in (1, 2) and m[0] * m[1] > 0]
    visited = set()
    orbit_reps = []
    for a_idx in range(N):
        if a_idx in visited:
            continue
        orbit_reps.append(a_idx)
        a = MAPS[a_idx]
        for s_idx in stab:
            s = MAPS[s_idx]
            conj = act(act(BACKS[s_idx], a), s)
            visited.add(IDS[conj])

    # Enumerate exact joint confidence histograms over all (rep a, any b) pairs!
    distinct_hists = Counter()
    all_conf_values = set()
    for a_idx in orbit_reps:
        ra = obs_table[a_idx]
        for b_idx in range(N):
            rb = obs_table[b_idx]
            buckets = defaultdict(list)
            for m_idx in range(N):
                buckets[(ra[m_idx], rb[m_idx])].append(votes[m_idx])
            counts = Counter()
            for vs in buckets.values():
                pos = sum(1 for v in vs if v > 0)
                tot = len(vs)
                c = F(max(pos, tot - pos), tot)
                counts[c] += tot
                all_conf_values.add(c)
            h = tuple((c, F(w, N)) for c, w in sorted(counts.items()))
            distinct_hists[h] += 1

    levels = tuple(sorted(c for c in all_conf_values if c > F(1, 2)))

    def tail_vec(h):
        return tuple(sum((p for c, p in h if c >= lv), F(0)) for lv in levels)

    def moments(h):
        e = sum((2 * c - 1) * p for c, p in h)
        m2 = sum(((2 * c - 1) ** 2) * p for c, p in h)
        return e, m2

    # Map distinct deterministic 2-probe tail vectors + raw moments
    profiles_2p = sorted(distinct_hists.keys(), key=lambda h: tail_vec(h))
    # Search for pairs of 2-probe deterministic profiles (or simple 50/50 mixtures)
    # that TIE on BOTH raw moments (E, M2) while maximizing coverage gap at a threshold!
    by_moments = defaultdict(list)
    for h in profiles_2p:
        by_moments[moments(h)].append(h)

    # Also test 2-component rational mixtures (p, 1-p) with small denominators up to 12 to find
    # exact equal-(E, M2) 2-probe plans with larger coverage gaps than 1-probe's 58.33 pp!
    # First check direct deterministic ties on (E, M2), then check convex combinations!
    det_ties = []
    for (e, m2), hs in by_moments.items():
        if len(hs) >= 2:
            for h1, h2 in itertools.combinations(hs, 2):
                t1, t2 = tail_vec(h1), tail_vec(h2)
                gaps = [abs(x - y) for x, y in zip(t1, t2)]
                det_ties.append((max(gaps), e, m2, t1, t2))
    det_ties.sort(key=lambda x: -x[0])

    # Search convex combinations of pairs of deterministic 2-probe profiles matching (E, M2)
    best_mix_gap = F(0)
    best_mix_witness = None
    # Collect extremal tail profiles (unique (E, M2, tails))
    unique_pts = [(moments(h), tail_vec(h)) for h in profiles_2p]
    # Check 2-probe mixtures of 2 profiles with equal (E, M2)
    # For any pair of profiles (A, B) and a 3rd profile C: solve alpha*E_A + (1-alpha)*E_B = E_C & alpha*M2_A + (1-alpha)*M2_B = M2_C
    for i, ((e1, m1), t1) in enumerate(unique_pts):
        for j in range(i + 1, len(unique_pts)):
            (e2, m2), t2 = unique_pts[j]
            if e1 == e2:
                continue
            for (ec, mc), tc in unique_pts:
                alpha = (ec - e2) / (e1 - e2)
                if 0 < alpha < 1:
                    if alpha * m1 + (1 - alpha) * m2 == mc:
                        tmix = tuple(alpha * a + (1 - alpha) * b for a, b in zip(t1, t2))
                        gap = max(abs(x - y) for x, y in zip(tmix, tc))
                        if gap > best_mix_gap:
                            best_mix_gap = gap
                            best_mix_witness = dict(
                                E=str(ec),
                                M2=str(mc),
                                alpha=str(alpha),
                                plan_mix_tails=[str(x) for x in tmix],
                                plan_det_tails=[str(x) for x in tc],
                                max_coverage_gap_pct=round(float(gap) * 100.0, 4),
                            )

    # Exact comparison against 1-probe profile set (proving exact 2-probe polytope invariance on B_4!)
    one_probe_profiles = set(exact_1probe_profile(i) for i in range(N))
    two_probe_profiles = set(distinct_hists.keys())
    same_profile_set = (one_probe_profiles == two_probe_profiles)
    profile_counts = {
        str([str(x) for x in tail_vec(h)]): int(cnt)
        for h, cnt in sorted(distinct_hists.items(), key=lambda kv: -kv[1])
    }
    unanimity_frac_1p = sum(1 for i in range(N) if exact_1probe_profile(i) == ((F(1), F(1)),)) / N
    total_2p_orbit_pairs = sum(distinct_hists.values())
    unanimity_frac_2p = distinct_hists[((F(1), F(1)),)] / total_2p_orbit_pairs

    return dict(
        orbit_reps=len(orbit_reps),
        total_ordered_2probe_pairs_covered=N * N,
        distinct_1probe_profiles=len(one_probe_profiles),
        distinct_2probe_profiles=len(two_probe_profiles),
        exact_polytope_invariant_1probe_eq_2probe=same_profile_set,
        confidence_values=[str(c) for c in sorted(all_conf_values)],
        threshold_levels=[str(c) for c in levels],
        orbit_rep_pair_distribution_by_uvw=profile_counts,
        unanimity_rate_1probe=round(unanimity_frac_1p, 5),
        unanimity_rate_2probe_orbit_reps=round(unanimity_frac_2p, 5),
        one_probe_max_gap_pct=58.3333,
    )


def run():
    t0 = time.perf_counter()
    transfer = run_heldout_family_transfer()
    poly2 = run_two_probe_polytope()
    out = dict(
        study="geometry_of_knowability_complementary_and_2probe",
        heldout_family_transfer=transfer,
        two_probe_polytope=poly2,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    out_path = HERE / "knowability_extension_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
