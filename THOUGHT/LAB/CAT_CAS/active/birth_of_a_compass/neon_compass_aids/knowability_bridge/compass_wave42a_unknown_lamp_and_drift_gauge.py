#!/usr/bin/env python3
"""Coordinate-free online consequence gauges for Reader 84: unknown shared-lamp
correspondence x polarity and silent mid-stream polarity drift.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave42a_unknown_lamp_and_drift_gauge.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Coordinate-free online consequence gauges for Reader 84 under (1) unknown shared-lamp correspondence x polarity and (2) silent mid-stream polarity drift
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite online calibration over real pairs84.json failure stream
Research-Gate: diagnostic coordinate-free unknown-lamp and mid-stream drift tests on Reader 84
"""
import hashlib, json, sys
from collections import Counter
from itertools import permutations
from math import comb
from pathlib import Path
from random import Random

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "self_expanding_compass" / "recursive_semiosis"
OUT = HERE / "compass_wave42a_unknown_lamp_and_drift_gauge_results.json"
BANKS = ("near84", "far84"); START = {"near84": 784000, "far84": 785000}; DIST = {"near84": 3, "far84": 5}
ORDERS, MUE, MAX_N = 64, 39, 256
E_SHA = "9f43847c2504ff1876774a1cb6d9889d8c6033975641b603e7d892e46a7e57a4"
TOTAL_FAILURES = 9866
EXPECTED_ERASE = {"near84": 2273, "far84": 2071}; EXPECTED_BINARY = {"near84": 2299, "far84": 2083}; EXPECTED_RULE = {"near84": 2409, "far84": 2152}
PERM_BASE, COIN_BASE, DRIFT_SCRAM_BASE = 410000, 910000, 920000
MODES = (("seed_block_order", 0), ("row_order", 1))
N_PER_ARM = (10, 20, 40, 60, 80); N_CAL = tuple(12 * n for n in N_PER_ARM); MAX_CAL = 12 * max(N_PER_ARM)
ENVS = (("aligned_env", 0, 0), ("shifted_inverted_env", 3, 1))
SCHEDULES = ("single_flip_mid", "double_flip_thirds")
ARMS2 = ("naive_reader84", "lock_forever_n256", "erase_no_source", "cusum_ab_reader84", "cusum_ab_compass_rule", "scrambled_ok_control")
sys.path.insert(0, str(R))
from run82 import scene


def env_index(d, s, td, ts):
    return ((d - td) % 6) * 2 + (s ^ ts)


MAPS = {name: [env_index(h // 2, h % 2, td, ts) for h in range(12)] for name, td, ts in ENVS}
TRUE_H = {name: td * 2 + ts for name, td, ts in ENVS}


def argmax(v):
    return v.index(max(v))


def argmax_tie(vals, token):
    m = max(vals); tied = [i for i, v in enumerate(vals) if v == m]
    return tied[token % len(tied)]


def make_mass(w, states):
    fit_cache, cache = {}, {}

    def fits(j):
        if j not in fit_cache:
            ans = []
            for mask in range(1, 256):
                n = mask.bit_count()
                if n > 4:
                    continue
                ps = {(mask & x, w[x][j]) for x in states}
                if len(dict(ps)) == len(ps):
                    ans.append((mask, dict(ps), 280 // comb(8, n)))
            fit_cache[j] = ans
        return fit_cache[j]

    def mass(j, extra=()):
        extra = tuple(extra); key = (j, extra)
        if key not in cache:
            tot = 0
            for mask, table, prior in fits(j):
                cells = dict(table)
                for x, v in extra:
                    kk = x & mask
                    if kk in cells:
                        if cells[kk] != v:
                            break
                    else:
                        cells[kk] = v
                else:
                    tot += prior << (9 - len(cells))
            cache[key] = tot
        return cache[key]
    return mass


def reconstruct():
    pb = (R / "pairs84.json").read_bytes()
    if hashlib.sha256(pb).hexdigest() != E_SHA:
        raise SystemExit("pairs84 sha256 mismatch")
    counts = json.loads((R / "counts84.json").read_text(encoding="ascii"))
    traces = json.loads((R / "traces84.json").read_text(encoding="ascii"))
    sources = json.loads((R / "source84.json").read_text(encoding="ascii"))
    banks = {}; integrity = {"pairs_sha256": E_SHA, "source_rows": len(sources), "counts_replay_ok": True, "expected_baselines_match": True, "banks": {}}
    source_i = 0
    for bank in BANKS:
        log, li, rows, sums = traces[bank], 0, [], Counter()
        start, dist = START[bank], DIST[bank]
        for seed in range(start, start + 256):
            w, order = scene(seed); x = order[0]; nb = {x ^ (1 << i) for i in range(8)}
            seen = [y for y in order if y not in nb][:6]
            z = next(y for y in order if (x ^ y).bit_count() == dist and all((y ^ r).bit_count() > 1 for r in seen))
            dest = [z ^ (1 << i) for i in range(8)]; mass = make_mass(w, seen + [z])
            for t, g in permutations(range(6), 2):
                a, h = sources[source_i]; source_i += 1; u = x ^ (1 << a)
                hh = 2 * (w[u][t] != w[x][t]) + (w[u][g] != w[x][g])
                if hh != h:
                    raise SystemExit("source h mismatch")
                if h == 2:
                    continue
                rs, rt, rg, ra, rh, rz, rk, rj, acts, outs, rnull, rctrl = log[li]; li += 1
                opts = sorted(set(range(6)) - {t, g}); Random(100 * seed + 6 * t + g).shuffle(opts); k, j = opts[:2]
                if [rs, rt, rg, ra, rh, rz, rk, rj] != [seed, t, g, a, h, z, k, j]:
                    raise SystemExit("trace context mismatch")
                b = h & 1; T = mass(t, ()); M = mass(t, ((u, 1 - w[x][t]),))
                comp0, comp1, bina, era = [], [], [], []
                for y in dest:
                    gy = mass(k, ((y, w[z][k]),)); ey = mass(g, ((y, 1 - w[z][g]),)); uy = mass(g, ((y, 1 - w[z][g]), (u, w[x][g])))
                    comp0.append(gy * uy); comp1.append(gy * (ey - uy)); bina.append(gy * (T * ey - M * uy)); era.append(gy * ey)
                bit, binary, er = argmax(comp1 if b else comp0), argmax(bina), argmax(era)
                excl = max((i for i in range(8) if i != a), key=era.__getitem__); rule = a if b else excl
                w_all = tuple(int(w[dest[i]][g] != w[z][g] and w[dest[i]][k] == w[z][k]) for i in range(8))
                if [acts[0], acts[2], acts[3], acts[4], acts[5]] != [bit, binary, er, a, rule] or outs != [w_all[i] for i in acts]:
                    raise SystemExit("trace action/outcome replay mismatch")
                r84, rule_ok = [0] * 12, [0] * 12
                for d in range(6):
                    src = (g + d) % 6; cb = w[u][src] ^ w[x][src]
                    for s in (0, 1):
                        bd = cb ^ s; idx = d * 2 + s
                        r84[idx] = w_all[argmax(comp1 if bd else comp0)]; rule_ok[idx] = w_all[a if bd else excl]
                r84, rule_ok = tuple(r84), tuple(rule_ok)
                if r84[0] != w_all[bit] or rule_ok[0] != w_all[rule]:
                    raise SystemExit("aligned hypothesis mismatch")
                er_ok, bin_ok = w_all[er], w_all[binary]; rows.append((seed, r84, rule_ok, er_ok, bin_ok))
                sums["failures"] += 1; sums["ok_plus"] += r84[0]; sums["ok_minus"] += r84[1]
                sums["rule_aligned"] += rule_ok[0]; sums["rule_inverted"] += rule_ok[1]; sums["erase"] += er_ok; sums["binary"] += bin_ok
        if li != len(log):
            raise SystemExit("trace length mismatch")
        c = counts[bank]
        if (sums["failures"], sums["ok_plus"], sums["rule_aligned"], sums["erase"], sums["binary"]) != (c["failures"], c["bit"], c["rule"], c["erase"], c["binary"]):
            raise SystemExit("counts replay mismatch")
        if (sums["erase"], sums["binary"], sums["rule_aligned"]) != (EXPECTED_ERASE[bank], EXPECTED_BINARY[bank], EXPECTED_RULE[bank]):
            raise SystemExit("expected baseline mismatch")
        banks[bank] = rows; integrity["banks"][bank] = dict(sums)
    total = sum(len(banks[b]) for b in BANKS)
    if source_i != len(sources) or total != TOTAL_FAILURES:
        raise SystemExit("total source/failure mismatch")
    integrity["total_failures"] = total; integrity["total_sources"] = source_i
    return banks, integrity


def stat(vals, hits):
    s, h = sum(vals), sum(hits)
    return {"mean": s / float(ORDERS), "sum_over_orders": s, "min": min(vals), "max": max(vals), "orientation_recovery": h / float(ORDERS), "orientation_recovered": h, "tail_failed_orders": ORDERS - h}


def pair_summary(va, ha, vi, hi, names=("aligned_env", "shifted_inverted_env")):
    sa, si = stat(va, ha), stat(vi, hi); total, hits = sa["sum_over_orders"] + si["sum_over_orders"], sum(ha) + sum(hi)
    bal_vals = [(a + b) / 2.0 for a, b in zip(va, vi)]
    bal = {"mean": total / float(2 * ORDERS), "episode_sum_over_128": total, "min": min(bal_vals), "max": max(bal_vals), "orientation_recovery": hits / float(2 * ORDERS), "orientation_recovered": hits, "episodes": 2 * ORDERS}
    if sa["mean"] <= si["mean"]:
        wr = dict(sa); wr["regime"] = names[0]
    else:
        wr = dict(si); wr["regime"] = names[1]
    return {names[0]: sa, names[1]: si, "balanced_mean": bal, "worst_regime": wr}


def constant_pair(t0, t1):
    z = [0] * ORDERS; return pair_summary([t0] * ORDERS, z, [t1] * ORDERS, z)


def gain_block(total, base):
    d = total - ORDERS * base; return {"baseline": base, "mean_delta": d / float(ORDERS), "x64_delta": d}


def make_order(rows, bank_i, mode_i, oi):
    suffix = bank_i * 20000 + mode_i * 10000 + oi
    if mode_i == 0:
        perm = list(range(256)); Random(PERM_BASE + suffix).shuffle(perm); groups = [[] for _ in range(256)]; start = START[BANKS[bank_i]]
        for r in rows: groups[r[0] - start].append(r)
        ordered, ranks = [], []
        for pos, gi in enumerate(perm):
            grp = groups[gi]; ordered.extend(grp); ranks.extend([pos] * len(grp))
    else:
        perm = list(range(len(rows))); Random(PERM_BASE + suffix).shuffle(perm); ordered = [rows[i] for i in perm]; seen, ranks = {}, []
        for r in ordered:
            if r[0] not in seen: seen[r[0]] = len(seen)
            ranks.append(seen[r[0]])
    return ordered, ranks


def eval_part1(banks):
    panels = {}; snap_at = {12 * n: n for n in N_PER_ARM}
    for bi, bank in enumerate(BANKS):
        rows = banks[bank]; total_r84 = [sum(r[1][j] for r in rows) for j in range(12)]; total_rule = [sum(r[2][j] for r in rows) for j in range(12)]
        erase_tot, binary_tot = sum(r[3] for r in rows), sum(r[4] for r in rows); rule0_tot, r84_0_tot = total_rule[0], total_r84[0]
        naive_env0, naive_env1 = total_r84[MAPS["aligned_env"][0]], total_r84[MAPS["shifted_inverted_env"][0]]
        naive_summary = constant_pair(naive_env0, naive_env1)
        bt = {"failures": len(rows), "erase_no_source": erase_tot, "binary_no_source": binary_tot, "aligned_compass_rule": rule0_tot, "aligned_reader84": r84_0_tot, "naive_reader84_shifted_by_env": {"aligned_env": naive_env0, "shifted_inverted_env": naive_env1}}
        baseline_sums = {"erase_no_source": constant_pair(erase_tot, erase_tot), "binary_no_source": constant_pair(binary_tot, binary_tot), "aligned_compass_rule": constant_pair(rule0_tot, rule0_tot), "naive_reader84_shifted": naive_summary}
        modes_out = {}; map1 = MAPS["shifted_inverted_env"]
        for mode_name, mode_i in MODES:
            acc = {n: {en: {"gv": [], "gh": [], "rv": [], "rh": [], "sv": [], "sh": []} for en, _, _ in ENVS} for n in N_PER_ARM}
            for oi in range(ORDERS):
                ordered, ranks = make_order(rows, bi, mode_i, oi)
                pref_r, pref_u = [0] * 12, [0] * 12; ar0, au0, ar1, au1, coin_arm = [0] * 12, [0] * 12, [0] * 12, [0] * 12, [0] * 12
                rng = Random(COIN_BASE + bi * 20000 + mode_i * 10000 + oi); coins = [rng.getrandbits(1) for _ in range(MAX_CAL)]
                for t in range(MAX_CAL):
                    row = ordered[t]; r84, rule, h = row[1], row[2], t % 12
                    for j in range(12):
                        pref_r[j] += r84[j]; pref_u[j] += rule[j]
                    ar0[h] += r84[h]; au0[h] += rule[h]; m1 = map1[h]; ar1[h] += r84[m1]; au1[h] += rule[m1]; coin_arm[h] += coins[t]
                    if t + 1 in snap_at:
                        n, tok = snap_at[t + 1], ranks[t]
                        for en, armr, armu in (("aligned_env", ar0, au0), ("shifted_inverted_env", ar1, au1)):
                            cal = sum(armr); hr = argmax_tie(armr, tok); mr = MAPS[en][hr]; net = cal + total_r84[mr] - pref_r[mr]
                            acc[n][en]["gv"].append(net); acc[n][en]["gh"].append(int(hr == TRUE_H[en]))
                            calu = sum(armu); hu = argmax_tie(armu, tok); mu = MAPS[en][hu]; netu = calu + total_rule[mu] - pref_u[mu]
                            acc[n][en]["rv"].append(netu); acc[n][en]["rh"].append(int(hu == TRUE_H[en]))
                            hs = argmax_tie(coin_arm, tok); ms = MAPS[en][hs]; nets = cal + total_r84[ms] - pref_r[ms]
                            acc[n][en]["sv"].append(nets); acc[n][en]["sh"].append(int(hs == TRUE_H[en]))
            evals = {}
            for n in N_PER_ARM:
                a0, a1 = acc[n]["aligned_env"], acc[n]["shifted_inverted_env"]
                g = pair_summary(a0["gv"], a0["gh"], a1["gv"], a1["gh"]); rg = pair_summary(a0["rv"], a0["rh"], a1["rv"], a1["rh"]); sc = pair_summary(a0["sv"], a0["sh"], a1["sv"], a1["sh"])
                gw, rgw, nw, cw = g["worst_regime"]["mean"], rg["worst_regime"]["mean"], naive_summary["worst_regime"]["mean"], sc["worst_regime"]["mean"]
                ravg = 0.5 * (sc["aligned_env"]["orientation_recovery"] + sc["shifted_inverted_env"]["orientation_recovery"])
                ctrl_fail = bool(cw <= max(erase_tot, rule0_tot) + MUE and cw < gw and ravg <= 0.25)
                be, bra, brg = gw - erase_tot > MUE, gw - rule0_tot > MUE, gw - rgw > MUE
                crit = {"beats_erase_no_source_by_gt_mue": bool(be), "beats_aligned_compass_rule_by_gt_mue": bool(bra), "beats_compass_rule_12arm_gauge_by_gt_mue": bool(brg), "beats_binary_no_source_by_gt_mue": bool(gw - binary_tot > MUE), "beats_naive_reader84_shifted_by_gt_mue": bool(gw - nw > MUE), "scrambled_ok_control_fails": ctrl_fail, "sweet_spot_candidate": bool(be and bra and brg and ctrl_fail)}
                gs = g["worst_regime"]["sum_over_orders"]; gains = {"vs_erase_no_source": gain_block(gs, erase_tot), "vs_aligned_compass_rule": gain_block(gs, rule0_tot), "vs_compass_rule_12arm_gauge": gain_block(gs, rgw), "vs_binary_no_source": gain_block(gs, binary_tot), "vs_naive_reader84_shifted": gain_block(gs, nw)}
                evals[str(n)] = {"n_per_arm": n, "n_cal": 12 * n, "gauge_reader84": g, "compass_rule_12arm_gauge": rg, "scrambled_ok_control": sc, "naive_reader84_shifted": naive_summary, "gains_worst_regime": gains, "criteria": crit}
            modes_out[mode_name] = {"evaluations": evals}
        panels[bank] = {"bank_index": bi, "failures": len(rows), "baseline_totals": bt, "baseline_summaries": baseline_sums, "modes": modes_out}
    sweet = {mn: [n for n in N_PER_ARM if all(panels[b]["modes"][mn]["evaluations"][str(n)]["criteria"]["sweet_spot_candidate"] for b in BANKS)] for mn, _ in MODES}
    shared = sorted(set(sweet["seed_block_order"]) & set(sweet["row_order"])); verified = bool(shared); verdict = "UNKNOWN_LAMP_RESCUED" if verified else "PARTIAL_OR_WITHHELD"
    detail = {"criterion": "worst_regime mean net repairs beats erase_no_source, aligned_compass_rule and compass_rule_12arm_gauge by > MUE on both panels and both order modes at a shared positive n_per_arm, while scrambled_ok_control fails", "verified": verified, "sweet_spots_seed_block_order": sweet["seed_block_order"], "sweet_spots_row_order": sweet["row_order"], "shared_sweet_spots": shared}
    out = {"verdict": verdict, "verdict_detail": detail, "n_per_arm_grid": list(N_PER_ARM), "n_cal_grid": list(N_CAL), "hypotheses": [[h // 2, h % 2] for h in range(12)], "environment_regimes": [{"name": name, "true_delta": td, "true_sigma": ts, "true_arm": TRUE_H[name]} for name, td, ts in ENVS], "panels": panels, "sweet_spots": {"seed_block_order": sweet["seed_block_order"], "row_order": sweet["row_order"], "shared": shared}}
    return out, verdict


def lock(s0, s1, tie):
    return 0 if s0 > s1 else (1 if s1 > s0 else tie)


def schedule_template(name, T):
    if name == "single_flip_mid":
        b = T // 2; return [0 if i < b else 1 for i in range(T)], [0 if i < b else 1 for i in range(T)], 2
    b1, b2 = T // 3, (2 * T) // 3
    return [0 if i < b1 else (1 if i < b2 else 0) for i in range(T)], [0 if i < b1 else (1 if i < b2 else 2) for i in range(T)], 3


def run_lock(ordered, ts, ranks, ch, n=256):
    T = len(ordered); m = min(n, T); wins = [0, 0]; net = 0
    for i in range(m):
        x = i & 1; ok = ordered[i][ch][x ^ ts[i]]; wins[x] += ok; net += ok
    xhat = lock(wins[0], wins[1], ranks[m - 1] & 1 if m else 0)
    for i in range(m, T): net += ordered[i][ch][xhat ^ ts[i]]
    return net


def run_cusum(ordered, ts, segs, n_seg, ranks, ch, scrambled_seed=None, n_init=128, n_recal=128, H=10.0, margin=0.12):
    T = len(ordered); rng = Random(scrambled_seed) if scrambled_seed is not None else None; net = 0; triggers = []; pos = 0; first = True
    while pos < T:
        m = n_init if first else n_recal; first = False; end = min(T, pos + m); wins = [0, 0]; trials = [0, 0]; local = 0
        for i in range(pos, end):
            x = local & 1; actual = ordered[i][ch][x ^ ts[i]]; sig = rng.getrandbits(1) if rng is not None else actual
            wins[x] += sig; trials[x] += 1; net += actual; local += 1
        xhat = lock(wins[0], wins[1], ranks[end - 1] & 1 if end else 0); denom = trials[xhat] if trials[xhat] else 1; p_hat = wins[xhat] / float(denom); S = 0.0; pos = end
        while pos < T:
            i = pos; actual = ordered[i][ch][xhat ^ ts[i]]; net += actual; sig = rng.getrandbits(1) if rng is not None else actual
            S = max(0.0, S + (p_hat - margin - sig)); pos += 1
            if S >= H:
                triggers.append(i); break
    td = 0; fa = 0; seen = set()
    for i in triggers:
        seg = segs[i]
        if seg == 0: fa += 1
        elif seg not in seen: seen.add(seg); td += 1
        else: fa += 1
    return net, {"detections": len(triggers), "true_detections": td, "false_alarms": fa, "missed_transitions": (n_seg - 1) - len(seen)}


def eval_part2(banks):
    panels = {}
    for bi, bank in enumerate(BANKS):
        rows = banks[bank]; T = len(rows); erase_total = sum(r[3] for r in rows); tmpl = {name: schedule_template(name, T) for name in SCHEDULES}; modes_out = {}
        for mode_name, mode_i in MODES:
            acc = {s: {arm: {"vals": [], "det": 0, "td": 0, "fa": 0, "missed": 0} for arm in ARMS2} for s in SCHEDULES}
            for oi in range(ORDERS):
                ordered, ranks = make_order(rows, bi, mode_i, oi)
                for si, sname in enumerate(SCHEDULES):
                    ts, segs, n_seg = tmpl[sname]; naive_net = sum(ordered[i][1][ts[i]] for i in range(T)); lock_net = run_lock(ordered, ts, ranks, 1)
                    cus_r, det_r = run_cusum(ordered, ts, segs, n_seg, ranks, 1); cus_u, det_u = run_cusum(ordered, ts, segs, n_seg, ranks, 2)
                    scr_seed = DRIFT_SCRAM_BASE + bi * 40000 + mode_i * 20000 + si * 10000 + oi
                    scr_net, det_s = run_cusum(ordered, ts, segs, n_seg, ranks, 1, scrambled_seed=scr_seed)
                    vals = {"naive_reader84": naive_net, "lock_forever_n256": lock_net, "erase_no_source": erase_total, "cusum_ab_reader84": cus_r, "cusum_ab_compass_rule": cus_u, "scrambled_ok_control": scr_net}
                    dets = {"cusum_ab_reader84": det_r, "cusum_ab_compass_rule": det_u, "scrambled_ok_control": det_s}
                    for arm in ARMS2:
                        acc[sname][arm]["vals"].append(vals[arm])
                        if arm in dets:
                            d = dets[arm]; rec = acc[sname][arm]; rec["det"] += d["detections"]; rec["td"] += d["true_detections"]; rec["fa"] += d["false_alarms"]; rec["missed"] += d["missed_transitions"]
            sched_out = {}
            for sname in SCHEDULES:
                arms_out = {}
                for arm in ARMS2:
                    rec = acc[sname][arm]; v = rec["vals"]; st = {"mean": sum(v) / float(ORDERS), "sum_over_orders": sum(v), "min": min(v), "max": max(v), "orders": ORDERS}
                    if arm in ("cusum_ab_reader84", "cusum_ab_compass_rule", "scrambled_ok_control"):
                        st.update({"detections": rec["det"], "true_detections": rec["td"], "false_alarms": rec["fa"], "missed_transitions": rec["missed"]})
                    arms_out[arm] = st
                cm, lm, em, um, sm = (arms_out[a]["mean"] for a in ("cusum_ab_reader84", "lock_forever_n256", "erase_no_source", "cusum_ab_compass_rule", "scrambled_ok_control"))
                ctrl_fail = bool(sm <= max(lm, em) + MUE and sm < cm)
                crit = {"beats_lock_forever_n256_by_gt_mue": bool(cm - lm > MUE), "beats_erase_no_source_by_gt_mue": bool(cm - em > MUE), "beats_cusum_ab_compass_rule_by_gt_mue": bool(cm - um > MUE), "scrambled_ok_control_fails": ctrl_fail, "candidate": bool(cm - lm > MUE and cm - em > MUE and cm - um > MUE and ctrl_fail)}
                sched_out[sname] = {"arms": arms_out, "criteria": crit, "deltas": {"cusum_minus_lock": cm - lm, "cusum_minus_erase": cm - em, "cusum_minus_compass_rule": cm - um}}
            modes_out[mode_name] = sched_out
        panels[bank] = {"bank_index": bi, "failures": T, "erase_total": erase_total, "modes": modes_out}
    all_ok = all(panels[b]["modes"][m][s]["criteria"]["candidate"] for b in BANKS for m, _ in MODES for s in SCHEDULES)
    verdict = "DRIFT_RESCUED" if all_ok else "PARTIAL_OR_WITHHELD"
    detail = {"criterion": "cusum_ab_reader84 beats lock_forever_n256, erase_no_source and cusum_ab_compass_rule by > MUE on both panels, both drift schedules and both order modes, while scrambled_ok_control fails", "verified": all_ok}
    return {"verdict": verdict, "verdict_detail": detail, "panels": panels, "schedule_grid": list(SCHEDULES)}, verdict


def main():
    banks, integrity = reconstruct()
    p1, v1 = eval_part1(banks)
    p2, v2 = eval_part2(banks)
    protocol = {
        "name": "compass_wave42a_unknown_lamp_and_drift_gauge",
        "read_only_inputs": ["pairs84.json", "counts84.json", "traces84.json", "source84.json"],
        "part1_unknown_lamp": {
            "hypotheses": "12 arms h=(delta,sigma), delta in 0..5, sigma in 0..1; encoded h=2*delta+sigma",
            "environment": "hidden coherent (true_delta,true_sigma); arm h observes channel[((d-true_delta)%6)*2 + (s^true_sigma)]",
            "regimes": {"aligned_env": [0, 0], "shifted_inverted_env": [3, 1]},
            "calibration": "clean round-robin over 12 arms: trial t tests h=t%12; n_cal=12*n_per_arm; n_per_arm in [10,20,40,60,80]",
            "lock": "argmax_h sum(ok_h) with deterministic fair tie-break by order-structure rank token",
            "accounting": "net repairs include actual observed outcomes on every calibration trial plus deployed outcomes on all remaining failures",
            "gauge_uses_lamp_coordinates": False,
            "gauge_uses_hardcoded_thresholds": False,
            "controls": {"compass_rule_12arm_gauge": "same 12-arm round-robin gauge on Compass rule arm", "scrambled_ok_control": "lock signal replaced by fair deterministic coins; actual executed trial outcomes still charged"},
            "verdict_rule": "UNKNOWN_LAMP_RESCUED iff a shared n_per_arm satisfies > MUE over erase_no_source, aligned_compass_rule and compass_rule_12arm_gauge in worst environment regime on both panels and both order modes while scrambled_ok_control fails"
        },
        "part2_drift": {
            "schedules": {"single_flip_mid": "sigma=0 on [0,T//2), sigma=1 on [T//2,T)", "double_flip_thirds": "sigma=0 then 1 then 0 at T//3 and 2T//3"},
            "arms": list(ARMS2),
            "lock_forever_n256": "interleaved A/B on first 256 rows, lock sigma_hat, deploy forever",
            "cusum": {"n_init": 128, "n_recal": 128, "H_thresh": 10.0, "margin": 0.12, "p_hat": "wins of locked arm / its own calibration trial count; no panel rate", "statistic": "S_t=max(0,S_{t-1}+(p_hat-0.12-ok_t)); trigger at S_t>=10.0; recalibrate on fresh 128 interleaved A/B rows; charge all rows"},
            "detection_accounting": "first trigger in each post-change segment is a true detection; triggers in the initial segment or extra triggers in a segment are false alarms; missed_transitions counts post-change segments without a trigger",
            "scrambled_ok_control": "CUSUM+A/B decision signal replaced by fair deterministic coins; actual executed-action outcomes are charged",
            "verdict_rule": "DRIFT_RESCUED iff cusum_ab_reader84 beats lock_forever_n256, erase_no_source and cusum_ab_compass_rule by > MUE on both panels, both schedules and both order modes while scrambled_ok_control fails"
        },
        "permutation_seed": {"base": PERM_BASE, "formula": "PERM_BASE + bank_index*20000 + mode_index*10000 + order_index"},
        "mue": MUE,
        "orders_per_panel_mode": ORDERS
    }
    out = {
        "research_gate": "diagnostic coordinate-free unknown-lamp and mid-stream drift tests on Reader 84",
        "verdict": "BOTH_RESCUED" if (v1 == "UNKNOWN_LAMP_RESCUED" and v2 == "DRIFT_RESCUED") else "PARTIAL_OR_WITHHELD",
        "unknown_lamp_verdict": v1,
        "drift_verdict": v2,
        "mue": MUE,
        "protocol": protocol,
        "integrity": integrity,
        "part1_unknown_lamp": p1,
        "part2_drift": p2,
    }
    text = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    OUT.write_text(text + "\n", encoding="ascii")
    print(text)


if __name__ == "__main__":
    main()
