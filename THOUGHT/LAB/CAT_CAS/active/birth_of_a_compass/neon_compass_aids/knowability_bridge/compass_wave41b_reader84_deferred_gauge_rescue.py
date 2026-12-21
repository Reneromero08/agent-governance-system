#!/usr/bin/env python3
"""Online coordinate-free deferred consequence gauge rescue of Reader 84.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave41b_reader84_deferred_gauge_rescue.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Online coordinate-free deferred consequence gauge rescuing Reader 84 (compass-semiosis/007) from coherent guard-bit inversion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite online calibration over real pairs84.json failure stream
Research-Gate: diagnostic online deferred-gauge rescue of Reader 84 under coherent guard-bit inversion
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
OUT = HERE / "compass_wave41b_reader84_deferred_gauge_rescue_results.json"
BANKS = ("near84", "far84")
START = {"near84": 784000, "far84": 785000}
DIST = {"near84": 3, "far84": 5}
N_GRID = (0, 2, 4, 8, 16, 32, 64, 128, 256)
ORDERS, MUE, MAX_N = 64, 39, 256
E_SHA = "9f43847c2504ff1876774a1cb6d9889d8c6033975641b603e7d892e46a7e57a4"
TOTAL_FAILURES = 9866
EXPECTED_ERASE = {"near84": 2273, "far84": 2071}
EXPECTED_BINARY = {"near84": 2299, "far84": 2083}
EXPECTED_RULE = {"near84": 2409, "far84": 2152}
PERM_BASE, COIN_BASE = 410000, 910000
MODES = (("seed_block_order", 0), ("row_order", 1))
KEYS = ("g_al", "g_in", "rg_al", "rg_in", "sc_al", "sc_in", "ws_al", "ws_in")
sys.path.insert(0, str(R))
from run82 import scene


def argmax(v):
    return v.index(max(v))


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
        extra = tuple(extra)
        key = (j, extra)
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
    banks = {}
    integrity = {"pairs_sha256": E_SHA, "source_rows": len(sources), "counts_replay_ok": True, "expected_baselines_match": True, "banks": {}}
    source_i = 0
    for bank in BANKS:
        log, li, rows, sums = traces[bank], 0, [], Counter()
        start, dist = START[bank], DIST[bank]
        for seed in range(start, start + 256):
            w, order = scene(seed)
            x = order[0]
            nb = {x ^ (1 << i) for i in range(8)}
            seen = [y for y in order if y not in nb][:6]
            z = next(y for y in order if (x ^ y).bit_count() == dist and all((y ^ r).bit_count() > 1 for r in seen))
            dest = [z ^ (1 << i) for i in range(8)]
            mass = make_mass(w, seen + [z])
            for t, g in permutations(range(6), 2):
                a, h = sources[source_i]
                source_i += 1
                u = x ^ (1 << a)
                hh = 2 * (w[u][t] != w[x][t]) + (w[u][g] != w[x][g])
                if hh != h:
                    raise SystemExit("source h mismatch")
                if h == 2:
                    continue
                rs, rt, rg, ra, rh, rz, rk, rj, acts, outs, rnull, rctrl = log[li]
                li += 1
                opts = sorted(set(range(6)) - {t, g})
                Random(100 * seed + 6 * t + g).shuffle(opts)
                k, j = opts[:2]
                if [rs, rt, rg, ra, rh, rz, rk, rj] != [seed, t, g, a, h, z, k, j]:
                    raise SystemExit("trace context mismatch")
                b = h & 1
                T = mass(t, ())
                M = mass(t, ((u, 1 - w[x][t]),))
                comp, bina, era, dinv = [], [], [], []
                for y in dest:
                    gy = mass(k, ((y, w[z][k]),))
                    ey = mass(g, ((y, 1 - w[z][g]),))
                    uy = mass(g, ((y, 1 - w[z][g]), (u, w[x][g])))
                    comp.append(gy * (ey - uy if b else uy))
                    bina.append(gy * (T * ey - M * uy))
                    era.append(gy * ey)
                    dinv.append(gy * (uy if b else ey - uy))
                bit, inv_act, binary, er = argmax(comp), argmax(dinv), argmax(bina), argmax(era)
                excl = max((i for i in range(8) if i != a), key=era.__getitem__)
                rule = a if b else excl
                rule_inv = a if b == 0 else excl
                w_all = tuple(int(w[dest[i]][g] != w[z][g] and w[dest[i]][k] == w[z][k]) for i in range(8))
                if [acts[0], acts[2], acts[3], acts[4], acts[5]] != [bit, binary, er, a, rule] or outs != [w_all[i] for i in acts]:
                    raise SystemExit("trace action/outcome replay mismatch")
                okp, okm = w_all[bit], w_all[inv_act]
                rows.append((seed, okp, okm, w_all[rule], w_all[rule_inv], w_all[er], w_all[binary]))
                sums["ok_plus"] += okp; sums["ok_minus"] += okm
                sums["rule_aligned"] += w_all[rule]; sums["rule_inverted"] += w_all[rule_inv]
                sums["erase"] += w_all[er]; sums["binary"] += w_all[binary]; sums["failures"] += 1
        if li != len(log):
            raise SystemExit("trace length mismatch")
        c = counts[bank]
        if (sums["failures"], sums["ok_plus"], sums["rule_aligned"], sums["erase"], sums["binary"]) != (c["failures"], c["bit"], c["rule"], c["erase"], c["binary"]):
            raise SystemExit("counts replay mismatch")
        if (sums["erase"], sums["binary"], sums["rule_aligned"]) != (EXPECTED_ERASE[bank], EXPECTED_BINARY[bank], EXPECTED_RULE[bank]):
            raise SystemExit("expected baseline mismatch")
        banks[bank] = rows
        integrity["banks"][bank] = dict(sums)
    total = sum(len(banks[b]) for b in BANKS)
    if source_i != len(sources) or total != TOTAL_FAILURES:
        raise SystemExit("total source/failure mismatch")
    integrity["total_failures"] = total
    integrity["total_sources"] = source_i
    return banks, integrity


def baselines_for(rows):
    vals = [0, 0, 0, 0, 0, 0]
    for r in rows:
        for i in range(6):
            vals[i] += r[i + 1]
    return tuple(vals)


def lock(s0, s1, tie):
    return 0 if s0 > s1 else (1 if s1 > s0 else tie)


def stat(vals, hits):
    s, h = sum(vals), sum(hits)
    return {"mean": s / float(ORDERS), "sum_over_orders": s, "min": min(vals), "max": max(vals), "orientation_recovery": h / float(ORDERS), "orientation_recovered": h, "tail_failed_orders": ORDERS - h}


def pair_summary(va, ha, vi, hi):
    sa, si = stat(va, ha), stat(vi, hi)
    bal_vals = [(a + b) / 2.0 for a, b in zip(va, vi)]
    total, hits = sa["sum_over_orders"] + si["sum_over_orders"], sum(ha) + sum(hi)
    bal = {"mean": total / float(2 * ORDERS), "episode_sum_over_128": total, "min": min(bal_vals), "max": max(bal_vals), "orientation_recovery": hits / float(2 * ORDERS), "orientation_recovered": hits, "episodes": 2 * ORDERS}
    if sa["mean"] <= si["mean"]:
        wr = dict(sa); wr["regime"] = "aligned"
    else:
        wr = dict(si); wr["regime"] = "inverted"
    return {"aligned": sa, "inverted": si, "balanced_mean": bal, "worst_regime": wr}


def gain_block(total, base):
    d = total - ORDERS * base
    return {"baseline": base, "mean_delta": d / float(ORDERS), "x64_delta": d}


def gains_for(summary, base):
    s = summary["sum_over_orders"]
    return {"vs_erase_no_source": gain_block(s, base[4]), "vs_compass_rule_aligned": gain_block(s, base[2]), "vs_compass_rule_inverted": gain_block(s, base[3]), "vs_binary_no_source": gain_block(s, base[5])}


def control_fails(ctrl, gauge_worst, ceiling, kind):
    cw = ctrl["worst_regime"]["mean"]
    ravg = 0.5 * (ctrl["aligned"]["orientation_recovery"] + ctrl["inverted"]["orientation_recovery"])
    below = (cw <= ceiling + MUE) and (cw < gauge_worst)
    return bool(below and (abs(ravg - 0.5) <= 0.125 if kind == "scrambled" else ravg <= 0.25))


def eval_mode(rows, bank_i, mode_i, base):
    groups = [[] for _ in range(256)]
    start = START[BANKS[bank_i]]
    for r in rows:
        groups[r[0] - start].append(r)
    acc = {n: {k: ([], []) for k in KEYS} for n in N_GRID}
    for oi in range(ORDERS):
        suffix = bank_i * 20000 + mode_i * 10000 + oi
        if mode_i == 0:
            perm = list(range(256)); Random(PERM_BASE + suffix).shuffle(perm)
            ordered, ranks = [], []
            for pos, gi in enumerate(perm):
                grp = groups[gi]; ordered.extend(grp); ranks.extend([pos] * len(grp))
        else:
            perm = list(range(len(rows))); Random(PERM_BASE + suffix).shuffle(perm)
            ordered = [rows[i] for i in perm]
            seen, ranks = {}, []
            for r in ordered:
                if r[0] not in seen:
                    seen[r[0]] = len(seen)
                ranks.append(seen[r[0]])
        crng = Random(COIN_BASE + suffix)
        coins = [crng.getrandbits(1) for _ in range(MAX_N)]
        total_op = sum(r[1] for r in ordered); total_om = sum(r[2] for r in ordered)
        total_rp = sum(r[3] for r in ordered); total_rm = sum(r[4] for r in ordered)
        for n in N_GRID:
            so0 = so1 = si0 = si1 = ro0 = ro1 = ri0 = ri1 = co0 = co1 = pre_op = pre_om = pre_rp = pre_rm = 0
            for i in range(n):
                r = ordered[i]; pre_op += r[1]; pre_om += r[2]; pre_rp += r[3]; pre_rm += r[4]
                if i % 2 == 0:
                    so0 += r[1]; si0 += r[2]; ro0 += r[3]; ri0 += r[4]; co0 += coins[i]
                else:
                    so1 += r[2]; si1 += r[1]; ro1 += r[4]; ri1 += r[3]; co1 += coins[i]
            if n == 0:
                tie = la = li = rla = rli = lsc = cal_al = cal_in = rcal_al = rcal_in = cal_sc = 0
            else:
                tie = ranks[n - 1] & 1
                la, li, lsc = lock(so0, so1, tie), lock(si0, si1, tie), lock(co0, co1, tie)
                rla, rli = lock(ro0, ro1, tie), lock(ri0, ri1, tie)
                cal_al, cal_in, cal_sc = so0 + so1, si0 + si1, co0 + co1
                rcal_al, rcal_in = ro0 + ro1, ri0 + ri1
            rem_op, rem_om = total_op - pre_op, total_om - pre_om
            rem_rp, rem_rm = total_rp - pre_rp, total_rm - pre_rm
            g_al = cal_al + (rem_op if la == 0 else rem_om)
            g_in = cal_in + (rem_op if li == 1 else rem_om)
            rg_al = rcal_al + (rem_rp if rla == 0 else rem_rm)
            rg_in = rcal_in + (rem_rp if rli == 1 else rem_rm)
            sc_al = cal_sc + (rem_op if lsc == 0 else rem_om)
            sc_in = cal_sc + (rem_op if lsc == 1 else rem_om)
            wla, wli = (la, li) if n == 0 else (1 - la, 1 - li)
            ws_al = cal_al + (rem_op if wla == 0 else rem_om)
            ws_in = cal_in + (rem_op if wli == 1 else rem_om)
            d = acc[n]
            d["g_al"][0].append(g_al); d["g_al"][1].append(int(la == 0))
            d["g_in"][0].append(g_in); d["g_in"][1].append(int(li == 1))
            d["rg_al"][0].append(rg_al); d["rg_al"][1].append(int(rla == 0))
            d["rg_in"][0].append(rg_in); d["rg_in"][1].append(int(rli == 1))
            d["sc_al"][0].append(sc_al); d["sc_al"][1].append(int(lsc == 0))
            d["sc_in"][0].append(sc_in); d["sc_in"][1].append(int(lsc == 1))
            d["ws_al"][0].append(ws_al); d["ws_al"][1].append(int(wla == 0))
            d["ws_in"][0].append(ws_in); d["ws_in"][1].append(int(wli == 1))
    out, ceiling = {}, max(base[4], base[2], base[3])
    for n in N_GRID:
        a = acc[n]
        gauge = pair_summary(a["g_al"][0], a["g_al"][1], a["g_in"][0], a["g_in"][1])
        rule_gauge = pair_summary(a["rg_al"][0], a["rg_al"][1], a["rg_in"][0], a["rg_in"][1])
        scrambled = pair_summary(a["sc_al"][0], a["sc_al"][1], a["sc_in"][0], a["sc_in"][1])
        wrong = pair_summary(a["ws_al"][0], a["ws_al"][1], a["ws_in"][0], a["ws_in"][1])
        wr = gauge["worst_regime"]; wm = wr["mean"]
        rg_wm = rule_gauge["worst_regime"]["mean"]
        sc_fail = control_fails(scrambled, wm, ceiling, "scrambled")
        ws_fail = control_fails(wrong, wm, ceiling, "wrong_sign")
        be, bra, bri = wm - base[4] > MUE, wm - base[2] > MUE, wm - base[3] > MUE
        bstrong = wm - ceiling > MUE
        brg = wm - rg_wm > MUE
        crit = {"beats_erase_no_source_by_gt_mue": bool(be), "beats_compass_rule_aligned_by_gt_mue": bool(bra), "beats_compass_rule_inverted_by_gt_mue": bool(bri), "beats_stronger_compass_rule_by_gt_mue": bool(bstrong), "beats_compass_rule_with_gauge_by_gt_mue": bool(brg), "scrambled_ok_control_fails": sc_fail, "wrong_sign_lock_control_fails": ws_fail, "sweet_spot_candidate": bool(n > 0 and be and bstrong and brg and sc_fail and ws_fail)}
        out[str(n)] = {"n": n, "aligned": gauge["aligned"], "inverted": gauge["inverted"], "balanced_mean": gauge["balanced_mean"], "worst_regime": wr, "compass_rule_with_gauge": rule_gauge, "head_to_head_vs_rule_with_gauge_worst_delta": wm - rg_wm, "gains_worst_regime": gains_for(wr, base), "negative_controls": {"scrambled_ok_control": scrambled, "wrong_sign_lock_control": wrong}, "criteria": crit}
    return out


def main():
    banks, integrity = reconstruct()
    panels = {}
    for bi, bank in enumerate(BANKS):
        rows = banks[bank]
        base = baselines_for(rows)
        base_obj = {"naive_reader84_no_gauge": {"aligned": base[0], "inverted": base[1]}, "compass_rule": {"aligned": base[2], "inverted": base[3], "rule_aligned": base[2], "rule_inverted": base[3]}, "rule_aligned": base[2], "rule_inverted": base[3], "erase_no_source": {"aligned": base[4], "inverted": base[4], "total": base[4]}, "binary_no_source": {"aligned": base[5], "inverted": base[5], "total": base[5]}, "erase": base[4], "binary": base[5], "mue": MUE, "expected": {"erase": EXPECTED_ERASE[bank], "binary": EXPECTED_BINARY[bank], "rule_aligned": EXPECTED_RULE[bank]}}
        evals = {mode_name: eval_mode(rows, bi, mode_i, base) for mode_name, mode_i in MODES}
        panels[bank] = {"bank_index": bi, "failures": len(rows), "baselines": base_obj, "evaluations": evals}
    sweet = {}
    for mode_name, _ in MODES:
        sweet[mode_name] = [n for n in N_GRID if n > 0 and all(panels[b]["evaluations"][mode_name][str(n)]["criteria"]["sweet_spot_candidate"] for b in BANKS)]
    common = sorted(set(sweet["seed_block_order"]) & set(sweet["row_order"]))
    verified = bool(sweet["seed_block_order"] and sweet["row_order"])
    verdict = "RESCUE_VERIFIED" if verified else "PARTIAL_OR_WITHHELD"
    protocol = {"name": "interleaved_ab_consequence_gauge", "coordinate_free": True, "uses_lamp_coordinates_in_gauge": False, "hardcoded_panel_thresholds_in_gauge": False, "n_grid": list(N_GRID), "orders_per_panel_mode": ORDERS, "order_modes": ["seed_block_order", "row_order"], "regimes": {"aligned": "raw guard bit is b; true_sigma=0", "inverted": "raw guard bit is 1-b; true_sigma=1; sigma_hat=1 flips to b and rescues"}, "trial_schedule": "calibration row i even tries sigma=0; odd tries sigma=1; observe only scalar ok in {0,1}", "observed_outcome": "ok_plus if tried sigma equals true_sigma else ok_minus", "lock_rule": "0 if sum_0>sum_1; 1 if sum_1>sum_0; tie -> 0 on even seed-order index else 1", "tie_seed_order_index": "seed_block_order: position of seed block in permuted 256-seed list; row_order: first-appearance rank of final calibration row seed in permuted row stream", "n_zero": "no calibration; default sigma_hat=0; identical to naive_reader84_no_gauge", "calibration_accounting": "net repairs include actual observed outcomes on all calibration trials plus deployed outcomes on remaining failures", "deployment": "sigma_hat matching true_sigma yields ok_plus; mismatch yields ok_minus", "permutation_seeds": {"base": PERM_BASE, "formula": "PERM_BASE + bank_index*20000 + mode_index*10000 + order_index", "order_index_range": [0, 63]}, "scramble_coins": {"base": COIN_BASE, "formula": "COIN_BASE + bank_index*20000 + mode_index*10000 + order_index", "bits": MAX_N}}
    out = {"research_gate": "diagnostic online deferred-gauge rescue of Reader 84 under coherent guard-bit inversion", "verdict": verdict, "mue": MUE, "protocol": protocol, "integrity": integrity, "panels": panels, "sweet_spots": {"seed_block_order": sweet["seed_block_order"], "row_order": sweet["row_order"], "shared": common}, "verdict_detail": {"criterion": "worst_regime mean net repairs beats erase_no_source and stronger compass_rule by > MUE on both panels at a sweet-spot n>0 while both negative controls fail; required in both order modes", "verified": verified, "sweet_spots_seed_block_order": sweet["seed_block_order"], "sweet_spots_row_order": sweet["row_order"], "shared_sweet_spots": common}}
    text = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    OUT.write_text(text + "\n", encoding="ascii")
    print(text)


if __name__ == "__main__":
    main()
