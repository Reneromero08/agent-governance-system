"""
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B compass_wave47b_kbqa_remote_mark_identifiability.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: one-remote-mark neighborhood and holonomy identifiability answering KBQA-20261221185432
BRANCH_STATUS: OPEN
OFF_MOONSHOT: coordinate-free reversible transport identifiability diagnostic, no spacetime dimension claim.

One remote pi-phase mark, charged by placement distance and readout time.
"""
import json
import math
import os
import random
from fractions import Fraction
from itertools import combinations

HOEFF_CONST = 2.0 * math.log(2.0 / 0.01)


def fstr(x):
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def shots(gap):
    if gap is None or gap <= 0:
        return None
    g = float(gap)
    return int(math.ceil(HOEFF_CONST / (g * g)))


def mdiff(A, B):
    return max(abs(A[i][j] - B[i][j]) for i in range(len(A)) for j in range(len(B)))


def first_diff_mats(A, B):
    for t in range(min(len(A), len(B))):
        if mdiff(A[t], B[t]) != 0:
            return t
    return None


def first_prob_diff_all(A, B):
    for t in range(min(len(A), len(B))):
        p = len(A[t])
        for b in range(p):
            for a in range(p):
                if A[t][b][a] ** 2 != B[t][b][a] ** 2:
                    return t
    return None


def max_prob_gap(A, B, tmax, scale, diag_only=False):
    best = Fraction(0, 1)
    stop = min(tmax, len(A) - 1, len(B) - 1)
    for t in range(stop + 1):
        den = scale ** t
        p = len(A[t])
        for b in range(p):
            if diag_only:
                fr = Fraction(abs(A[t][b][b] ** 2 - B[t][b][b] ** 2), den)
                if fr > best:
                    best = fr
            else:
                for a in range(p):
                    fr = Fraction(abs(A[t][b][a] ** 2 - B[t][b][a] ** 2), den)
                    if fr > best:
                        best = fr
    return best


# ---------- Part 1: 12-station all-time-echo pair ----------
def rooted_pair(switch):
    pairs = list(combinations(range(4), 2))
    mask = [[0] * 6 for _ in range(6)]
    for r, pair in enumerate(pairs):
        mask[int(0 not in pair)][r] = 1
        for i in range(4):
            mask[i + 2][r] = int((i in pair) != switch)
    rem = [row[:] for row in mask]
    raw = []
    for _ in range(3):
        chosen = [-1] * 6

        def dfs(row, used):
            if row == 6:
                return True
            for col in range(6):
                if rem[row][col] and not ((used >> col) & 1):
                    chosen[row] = col
                    if dfs(row + 1, used | (1 << col)):
                        return True
            return False

        if not dfs(0, 0):
            raise RuntimeError("no perfect matching")
        edges = [0] * 12
        for i, j in enumerate(chosen):
            edges[i] = j + 6
            edges[j + 6] = i
            rem[i][j] = 0
        raw.append(edges)
    raw.sort(key=lambda e: e[0])
    return raw


def graph3_from_edges(edges):
    adj = [[] for _ in range(12)]
    for edges_c in edges:
        for u in range(6):
            v = edges_c[u]
            adj[u].append(v)
            adj[v].append(u)
    for row in adj:
        row.sort()
    return adj


def bfs(adj, src):
    dist = [-1] * len(adj)
    dist[src] = 0
    queue = [src]
    for u in queue:
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def rev_ports(adj):
    rev = [[0] * len(adj[u]) for u in range(len(adj))]
    for u in range(len(adj)):
        for p, v in enumerate(adj[u]):
            rev[u][p] = adj[v].index(u)
    return rev


def g3_returns(adj, rev, mark, tmax):
    cur = [0] * 108
    for p in range(3):
        cur[p * 3 + p] = 1
    out = [[[cur[b * 3 + a] for a in range(3)] for b in range(3)]]
    for _ in range(tmax):
        nxt = [0] * 108
        for u in range(12):
            off = u * 9
            neg = -1 if (mark is not None and u == mark) else 1
            vs = (adj[u][0], adj[u][1], adj[u][2])
            rps = (rev[u][0], rev[u][1], rev[u][2])
            for c in range(3):
                a0 = cur[off + c]
                a1 = cur[off + 3 + c]
                a2 = cur[off + 6 + c]
                s = a0 + a1 + a2
                bs = ((2 * s - 3 * a0) * neg, (2 * s - 3 * a1) * neg, (2 * s - 3 * a2) * neg)
                for q in range(3):
                    dest = (vs[q] * 3 + rps[q]) * 3 + c
                    nxt[dest] += bs[q]
        cur = nxt
        out.append([[cur[b * 3 + a] for a in range(3)] for b in range(3)])
    return out


def apply_T3(adj, rev, mark, vec):
    out = [0] * 36
    for idx, val in enumerate(vec):
        if val:
            u, p = divmod(idx, 3)
            sign = -1 if (mark is not None and u == mark) else 1
            for q in range(3):
                coeff = (-1 if q == p else 2) * sign
                out[adj[u][q] * 3 + rev[u][q]] += coeff * val
    return out


def verify_sym3(adj, rev, S, mark):
    Tcols = []
    Pcols = []
    for j in range(36):
        vec = [0] * 36
        vec[j] = 1
        vec = apply_T3(adj, rev, mark, vec)
        Tcols.append(vec)
        for _ in range(5):
            vec = apply_T3(adj, rev, mark, vec)
        Pcols.append(vec)
    unit = 0
    for i in range(36):
        for j in range(36):
            dot = sum(Tcols[i][k] * Tcols[j][k] for k in range(36))
            unit = max(unit, abs(dot - (9 if i == j else 0)))
    P = [[Pcols[col][row] for col in range(36)] for row in range(36)]
    revd = 0
    for row in range(36):
        for col in range(36):
            revd = max(revd, abs(P[row][col] - P[S[col]][S[row]]))
    return unit, revd


def run_part1():
    left_edges = rooted_pair(False)
    right_edges = rooted_pair(True)
    adjL = graph3_from_edges(left_edges)
    adjR = graph3_from_edges(right_edges)
    revL = rev_ports(adjL)
    revR = rev_ports(adjR)
    distL = bfs(adjL, 0)
    distR = bfs(adjR, 0)
    shellL = sum(1 for d in distL if d == 2)
    shellR = sum(1 for d in distR if d == 2)
    S3L = [adjL[u][p] * 3 + revL[u][p] for u in range(12) for p in range(3)]
    S3R = [adjR[u][p] * 3 + revR[u][p] for u in range(12) for p in range(3)]

    H_MARK = 32
    passL = g3_returns(adjL, revL, None, H_MARK)
    passR = g3_returns(adjR, revR, None, H_MARK)
    passive_max24 = max(mdiff(passL[t], passR[t]) for t in range(25))

    unit_max = 0
    rev_max = 0
    for v in range(1, 12):
        for adj, rev, S in ((adjL, revL, S3L), (adjR, revR, S3R)):
            uu, rr = verify_sym3(adj, rev, S, v)
            unit_max = max(unit_max, uu)
            rev_max = max(rev_max, rr)

    retL = {}
    retR = {}
    marks = []
    for v in range(1, 12):
        RL = g3_returns(adjL, revL, v, H_MARK)
        RR = g3_returns(adjR, revR, v, H_MARK)
        retL[v] = RL
        retR[v] = RR
        tstar = first_diff_mats(RL, RR)
        tprob = first_prob_diff_all(RL, RR)
        gap = max_prob_gap(RL, RR, 16, 9, diag_only=False)
        diag_gap = max_prob_gap(RL, RR, 16, 9, diag_only=True)
        dmax = max(distL[v], distR[v])
        marks.append({
            "v": v,
            "d_left": distL[v],
            "d_right": distR[v],
            "t_star_left_vs_right": tstar,
            "t_star_prob_all_ports": tprob,
            "total_steps_d_plus_tstar": (dmax + tstar if tstar is not None else None),
            "max_prob_gap_t16_exact": fstr(gap),
            "max_prob_gap_t16": float(gap),
            "max_diag_prob_gap_t16_exact": fstr(diag_gap),
            "hoeffding_shots_delta_0.01": shots(gap),
            "blind_left_vs_right": tstar is None,
            "detect_left_mark_vs_passive_t": first_diff_mats(RL, passL),
            "detect_right_mark_vs_passive_t": first_diff_mats(RR, passR),
        })
    blind_sites = [m["v"] for m in marks if m["blind_left_vs_right"]]

    matched = {}
    for d in (1, 2, 3):
        vL = [v for v in range(1, 12) if distL[v] == d]
        vR = [v for v in range(1, 12) if distR[v] == d]
        plist = []
        best_pair = None
        best_gap = Fraction(-1, 1)
        min_t = None
        blind_pairs = []
        for a in vL:
            for b in vR:
                t = first_diff_mats(retL[a], retR[b])
                g = max_prob_gap(retL[a], retR[b], 16, 9, diag_only=False)
                plist.append([a, b, t, (d + t if t is not None else None), round(float(g), 12), shots(g)])
                if t is None:
                    blind_pairs.append([a, b])
                elif min_t is None or t < min_t:
                    min_t = t
                if g > best_gap:
                    best_gap = g
                    best_pair = [a, b]
        matched[f"d={d}"] = {
            "v_left": vL, "v_right": vR, "num_pairs": len(plist),
            "blind_pairs": blind_pairs, "min_first_diff_t": min_t,
            "min_total_steps_d_plus_tstar": (d + min_t if min_t is not None else None),
            "best_pair": best_pair, "max_prob_gap_t16": float(best_gap),
            "max_prob_gap_t16_exact": fstr(best_gap if best_gap >= 0 else Fraction(0, 1)),
            "min_hoeffding_shots_delta_0.01": shots(best_gap),
            "pairs": plist,
        }
    return {
        "shell_sizes": {"left_switch_False": shellL, "right_switch_True": shellR},
        "passive_echo_through_t24_max_abs_diff": passive_max24,
        "mark_symmetry": {
            "max_TtT_minus_9I": unit_max,
            "t6_reversal_max_diff": rev_max,
            "t6_reversal_rule": "(T_v^6)^T = S (T_v^6) S",
        },
        "marks": marks,
        "any_blind_site_left_vs_right": blind_sites,
        "distance_matched": matched,
    }


# ---------- Part 2: Wave 46A 4-port C4 holonomy and commutator ----------
def p4_returns(moves, start, mark, tmax):
    init = [0] * 16
    for p in range(4):
        init[p * 4 + p] = 1
    cur = {start: init}

    def snap():
        arr = cur.get(start)
        if arr is None:
            return [[0] * 4 for _ in range(4)]
        return [[arr[b * 4 + a] for a in range(4)] for b in range(4)]

    out = [snap()]
    m0, m1, m2, m3 = moves
    for _ in range(tmax):
        nxt = {}
        for u, arr in cur.items():
            neg = mark is not None and u == mark
            v0, v1, v2, v3 = m0(u), m1(u), m2(u), m3(u)
            for c in range(4):
                a0, a1, a2, a3 = arr[c], arr[4 + c], arr[8 + c], arr[12 + c]
                b0 = a1 + a2 + a3
                b1 = a0 + a2 - a3
                b2 = a0 - a1 + a3
                b3 = a0 + a1 - a2
                if neg:
                    b0, b1, b2, b3 = -b0, -b1, -b2, -b3
                if b0:
                    d = nxt.get(v0)
                    if d is None:
                        d = [0] * 16
                        nxt[v0] = d
                    d[8 + c] += b0
                if b1:
                    d = nxt.get(v1)
                    if d is None:
                        d = [0] * 16
                        nxt[v1] = d
                    d[12 + c] += b1
                if b2:
                    d = nxt.get(v2)
                    if d is None:
                        d = [0] * 16
                        nxt[v2] = d
                    d[c] += b2
                if b3:
                    d = nxt.get(v3)
                    if d is None:
                        d = [0] * 16
                        nxt[v3] = d
                    d[4 + c] += b3
        cur = nxt
        out.append(snap())
    return out


def make_z2_moves():
    return (
        lambda u: (u[0] + 1, u[1]),
        lambda u: (u[0], u[1] + 1),
        lambda u: (u[0] - 1, u[1]),
        lambda u: (u[0], u[1] - 1),
    )


def make_heis_moves():
    def m0(u):
        return (u[0] + 1, u[1], u[2])

    def m1(u):
        return (u[0], u[1] + 1, u[2] + u[0])

    def m2(u):
        return (u[0] - 1, u[1], u[2])

    def m3(u):
        return (u[0], u[1] - 1, u[2] - u[0])

    return (m0, m1, m2, m3)


def make_torus_moves(side):
    def m0(u):
        return ((u[0] + 1) % side, u[1])

    def m1(u):
        return (u[0], (u[1] + 1) % side)

    def m2(u):
        return ((u[0] - 1) % side, u[1])

    def m3(u):
        return (u[0], (u[1] - 1) % side)

    return (m0, m1, m2, m3)


def make_random_moves(n=24576, seed=470047):
    rng = random.Random(seed)

    def make():
        order = list(range(n))
        rng.shuffle(order)
        perm = [0] * n
        for k in range(0, n, 4):
            a, b, c, d = order[k], order[k + 1], order[k + 2], order[k + 3]
            perm[a], perm[b], perm[c], perm[d] = b, c, d, a
        return perm

    X = make()
    Y = make()
    Xi = [0] * n
    Yi = [0] * n
    for u in range(n):
        Xi[X[u]] = u
        Yi[Y[u]] = u
    return (lambda u: X[u], lambda u: Y[u], lambda u: Xi[u], lambda u: Yi[u])


def apply_word(moves, start, word):
    v = start
    for ch in word.replace("+", ""):
        v = moves[0](v) if ch == "X" else moves[1](v)
    return v


def norm_amp(val, t):
    if t % 2 == 0:
        return fstr(Fraction(val, 3 ** (t // 2)))
    return f"{val}/sqrt({3 ** t})"


def compare_returns(A, B, horizon, placement_d=2):
    tstar = first_diff_mats(A, B)
    tprob = first_prob_diff_all(A, B)
    mgH_all = max_prob_gap(A, B, horizon, 3, diag_only=False)
    mgH_diag = max_prob_gap(A, B, horizon, 3, diag_only=True)
    if tstar is None:
        return {
            "placement_distance": placement_d,
            "t_star": None, "t_star_prob_all_ports": None,
            "total_steps_d_plus_tstar": None,
            "max_abs_amplitude_gap_at_tstar_integer": 0,
            "max_abs_normalized_amplitude_gap_at_tstar": "0",
            "signed_port0_amplitude_gap_at_tstar_integer": 0,
            "signed_normalized_amplitude_gap_port0_at_tstar": "0",
            "max_diag_probability_gap_at_tstar": "0",
            "max_all_port_probability_gap_at_tstar": "0",
            "max_diag_probability_gap_through_horizon": fstr(mgH_diag),
            "max_all_port_probability_gap_through_horizon": fstr(mgH_all),
            "hoeffding_shots_at_tstar_all_ports": None,
            "hoeffding_shots_through_horizon_all_ports": shots(mgH_all),
            "coherent_amp_equiv_shots_at_tstar": None,
        }
    t = tstar
    Am, Bm = A[t], B[t]
    max_ad = mdiff(Am, Bm)
    s00 = Am[0][0] - Bm[0][0]
    pdiag = max(Fraction(abs(Am[b][b] ** 2 - Bm[b][b] ** 2), 3 ** t) for b in range(4))
    pall = max(Fraction(abs(Am[b][a] ** 2 - Bm[b][a] ** 2), 3 ** t) for b in range(4) for a in range(4))
    amp_norm_f = float(max_ad) / (3.0 ** (t / 2.0))
    return {
        "placement_distance": placement_d,
        "t_star": tstar,
        "t_star_prob_all_ports": tprob,
        "total_steps_d_plus_tstar": placement_d + tstar,
        "max_abs_amplitude_gap_at_tstar_integer": max_ad,
        "max_abs_normalized_amplitude_gap_at_tstar": norm_amp(max_ad, t),
        "signed_port0_amplitude_gap_at_tstar_integer": s00,
        "signed_normalized_amplitude_gap_port0_at_tstar": norm_amp(s00, t),
        "max_diag_probability_gap_at_tstar": fstr(pdiag),
        "max_all_port_probability_gap_at_tstar": fstr(pall),
        "max_diag_probability_gap_through_horizon": fstr(mgH_diag),
        "max_all_port_probability_gap_through_horizon": fstr(mgH_all),
        "hoeffding_shots_at_tstar_all_ports": shots(pall),
        "hoeffding_shots_through_horizon_all_ports": shots(mgH_all),
        "coherent_amp_equiv_shots_at_tstar": shots(amp_norm_f),
    }


WORDS = ("X+Y+", "Y+X+", "X+X+")


def network_record(moves, start, horizon):
    targets = {w: apply_word(moves, start, w) for w in WORDS}
    uniq = {}
    word_ret = {}
    for w in WORDS:
        tgt = targets[w]
        if tgt not in uniq:
            uniq[tgt] = p4_returns(moves, start, tgt, horizon)
        word_ret[w] = uniq[tgt]
    passive = p4_returns(moves, start, None, horizon)
    comps = {}
    for a, b in (("X+Y+", "Y+X+"), ("X+X+", "X+Y+"), ("X+X+", "Y+X+")):
        key = f"{a} vs {b}"
        comp = compare_returns(word_ret[a], word_ret[b], horizon)
        if targets[a] == targets[b]:
            comp["identical_forever_same_target"] = True
        comps[key] = comp
    first_nz = None
    for t in range(1, horizon + 1):
        if any(passive[t][i][j] for i in range(4) for j in range(4)):
            first_nz = t
            break
    tj = {w: (list(targets[w]) if isinstance(targets[w], tuple) else targets[w]) for w in WORDS}
    rec = {
        "targets": tj,
        "targets_X_Y_plus_equal_Y_X_plus": targets["X+Y+"] == targets["Y+X+"],
        "horizon": horizon,
        "passive_first_nonzero_return_step": first_nz,
        "passive_t4_matrix": passive[4] if horizon >= 4 else None,
        "comparisons": comps,
    }
    return rec, passive


def sep_record(A, B, label):
    t = first_diff_mats(A, B)
    return {
        "pair": label, "first_separating_t": t,
        "identical_through_t": (t - 1 if t is not None else None),
        "horizon": min(len(A), len(B)) - 1,
    }


def main():
    part1 = run_part1()
    rec_z2, pass_z2 = network_record(make_z2_moves(), (0, 0), 8)
    rec_heis, pass_heis = network_record(make_heis_moves(), (0, 0, 0), 10)
    rec_rand, pass_rand = network_record(make_random_moves(), 0, 10)

    passive_sep = [
        sep_record(pass_z2, pass_heis, "p4_abelian_flat_2d vs p4_nilpotent_heisenberg"),
        sep_record(pass_z2, pass_rand, "p4_abelian_flat_2d vs p4_noncommuting_4cycles"),
        sep_record(pass_heis, pass_rand, "p4_nilpotent_heisenberg vs p4_noncommuting_4cycles"),
    ]

    R_LOCAL = 10
    tor20 = make_torus_moves(20)
    tor24 = make_torus_moves(24)
    far_checks = []
    for mark_site, d in (((1, 0), 1), ((1, 1), 2)):
        r20 = p4_returns(tor20, (0, 0), mark_site, 19)
        r24 = p4_returns(tor24, (0, 0), mark_site, 19)
        direct_max = max(mdiff(r20[t], r24[t]) for t in range(20))
        strict_max_t = R_LOCAL - d - 1
        strict_max = max(mdiff(r20[t], r24[t]) for t in range(strict_max_t + 1))
        far_checks.append({
            "mark": list(mark_site), "d": d, "R": R_LOCAL,
            "required_t_lt_R_minus_d": R_LOCAL - d,
            "required_max_t_checked": strict_max_t,
            "required_max_abs_diff": strict_max,
            "stronger_direct_t_checked": 19,
            "stronger_direct_max_abs_diff": direct_max,
        })

    payload = {
        "question": "KBQA-20261221185432",
        "follows": "NEON-20261221100500",
        "part1_kbqa12": part1,
        "part2_holonomy": {
            "coin_C4": [[0, 1, 1, 1], [1, 0, 1, -1], [1, -1, 0, 1], [1, 1, -1, 0]],
            "networks": {
                "p4_abelian_flat_2d": rec_z2,
                "p4_nilpotent_heisenberg": rec_heis,
                "p4_noncommuting_4cycles": rec_rand,
            },
            "passive_separation": passive_sep,
            "far_field_blindness": {
                "control": "Z^2 torus side 20 vs side 24",
                "R": R_LOCAL,
                "checks": far_checks,
            },
        },
        "verdict": {
            "blind_sites_part1": part1["any_blind_site_left_vs_right"],
            "commutator_probe_first_diff_t": {
                "abelian_flat_2d": rec_z2["comparisons"]["X+Y+ vs Y+X+"]["t_star"],
                "nilpotent_heisenberg": rec_heis["comparisons"]["X+Y+ vs Y+X+"]["t_star"],
                "noncommuting_4cycles": rec_rand["comparisons"]["X+Y+ vs Y+X+"]["t_star"],
            },
        },
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compass_wave47b_kbqa_remote_mark.json")
    with open(out_path, "w", encoding="ascii") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print("KBQA-20261221185432 | one remote pi-phase mark | FRAME calibration")
    sh = part1["shell_sizes"]
    ms = part1["mark_symmetry"]
    print(f"Part1 shells left/right: {sh['left_switch_False']}/{sh['right_switch_True']}; passive t<=24 max_diff={part1['passive_echo_through_t24_max_abs_diff']}")
    print(f"Part1 symmetry: unitarity_diff={ms['max_TtT_minus_9I']}; t6_reversal_diff={ms['t6_reversal_max_diff']}")
    for m in part1["marks"]:
        print(f"  v={m['v']:2d} dL={m['d_left']} dR={m['d_right']} t*={m['t_star_left_vs_right']} "
              f"tot={m['total_steps_d_plus_tstar']} t*prob={m['t_star_prob_all_ports']} "
              f"gap16={m['max_prob_gap_t16']:.3e} shots={m['hoeffding_shots_delta_0.01']} blind={m['blind_left_vs_right']}")
    print(f"Part1 any blind site (left vs right): {part1['any_blind_site_left_vs_right']}")
    for d, info in part1["distance_matched"].items():
        print(f"  matched {d}: pairs={info['num_pairs']} blind={len(info['blind_pairs'])} "
              f"min_t*={info['min_first_diff_t']} min_tot={info['min_total_steps_d_plus_tstar']} "
              f"best_pair={info['best_pair']} max_gap16={info['max_prob_gap_t16']:.3e} shots={info['min_hoeffding_shots_delta_0.01']}")
    for name, rec in (("p4_abelian_flat_2d", rec_z2), ("p4_nilpotent_heisenberg", rec_heis),
                      ("p4_noncommuting_4cycles", rec_rand)):
        print(f"{name}: targets={rec['targets']} passive_first_nonzero={rec['passive_first_nonzero_return_step']}")
        for cname, comp in rec["comparisons"].items():
            print(f"  {cname}: t*={comp['t_star']} tot={comp['total_steps_d_plus_tstar']} "
                  f"amp={comp['max_abs_normalized_amplitude_gap_at_tstar']} "
                  f"pdiag={comp['max_diag_probability_gap_at_tstar']} "
                  f"pall={comp['max_all_port_probability_gap_at_tstar']} "
                  f"pallH={comp['max_all_port_probability_gap_through_horizon']} "
                  f"shotsH={comp['hoeffding_shots_through_horizon_all_ports']}")
    for rec in passive_sep:
        print(f"passive separation: {rec['pair']} first_t={rec['first_separating_t']} identical_through={rec['identical_through_t']}")
    for fc in far_checks:
        print(f"far-field blindness: mark={fc['mark']} d={fc['d']} R={fc['R']} "
              f"required_t<{fc['required_t_lt_R_minus_d']} diff={fc['required_max_abs_diff']} "
              f"direct_t<=19 diff={fc['stronger_direct_max_abs_diff']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
