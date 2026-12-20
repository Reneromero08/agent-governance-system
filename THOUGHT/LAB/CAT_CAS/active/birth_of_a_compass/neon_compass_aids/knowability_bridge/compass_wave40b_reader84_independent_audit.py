#!/usr/bin/env python3
"""Independent adversarial audit of Reader 84 and compass-semiosis/007.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave40b_reader84_independent_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Independent adversarial peer audit of Reader 84 (compass-semiosis/007)
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent audit of finite synthetic machine transfer gate
Research-Gate: diagnostic independent adversarial audit of registered lane compass-semiosis/007
"""
import hashlib, json, re, sys
from collections import Counter
from itertools import permutations
from math import comb
from pathlib import Path
from random import Random

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "self_expanding_compass" / "recursive_semiosis"
GATE = R.parents[4] / "_research" / "gates" / "compass-semiosis"
OUT = HERE / "compass_wave40b_reader84_independent_audit_results.json"
ARMS = ("bit", "full", "binary", "erase", "repeat", "rule")
BANKS = ("near84", "far84")
MUE = 39
E_SHA = "9f43847c2504ff1876774a1cb6d9889d8c6033975641b603e7d892e46a7e57a4"
sys.path.insert(0, str(R))
from run82 import scene

pb = (R / "pairs84.json").read_bytes()
pairs = json.loads(pb)
counts = json.loads((R / "counts84.json").read_text())
traces = json.loads((R / "traces84.json").read_text())
sources = json.loads((R / "source84.json").read_text())
lean = (R / "Transfer.lean").read_text()
result = json.loads((GATE / "007.result.json").read_text())
pairs_sha = hashlib.sha256(pb).hexdigest()
pairs_sha_ok = pairs_sha == result.get("sha256") == E_SHA
plan_sha_ok = pairs.get("plan_sha256") == hashlib.sha256((GATE / "007.plan.json").read_bytes()).hexdigest()
forbidden = sorted(t for t in ("sorry", "admit", "axiom", "unsafe") if re.search(r"\b" + t + r"\b", lean))
thms = re.findall(r"(?m)^\s*(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_.']*)", lean)
lean_ok = not forbidden and thms == ["preserve", "mixture"]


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


source_i = 0
failures = agree = h_mis = row_mis = act_mis = out_mis = dis_mis = 0
replayed, records, extra = {}, {}, {}
trace_ok = True
for bank, start, dist in (("near84", 784000, 3), ("far84", 785000, 5)):
    log = traces[bank]
    li = 0
    c = Counter()
    recs = []
    inv = invch = unrel = unrelst = etgt = efull = 0
    for seed in range(start, start + 256):
        w, order = scene(seed)
        x = order[0]
        nb = {x ^ (1 << i) for i in range(8)}
        seen = [y for y in order if y not in nb][:6]
        z = next(y for y in order if (x ^ y).bit_count() == dist
                 and all((y ^ r).bit_count() > 1 for r in seen))
        dest = [z ^ (1 << i) for i in range(8)]
        mass = make_mass(w, seen + [z])
        for t, g in permutations(range(6), 2):
            a, h = sources[source_i]
            source_i += 1
            u = x ^ (1 << a)
            hh = 2 * (w[u][t] != w[x][t]) + (w[u][g] != w[x][g])
            h_mis += int(hh != h)
            c["sources"] += 1
            if h == 2:
                continue
            row = log[li]
            li += 1
            rs, rt, rg, ra, rh, rz, rk, rj, acts, outs, rnull, rctrl = row
            opts = sorted(set(range(6)) - {t, g})
            Random(100 * seed + 6 * t + g).shuffle(opts)
            k, j = opts[:2]
            row_mis += int([rs, rt, rg, ra, rh, rz, rk, rj] != [seed, t, g, a, h, z, k, j])
            b = h & 1
            T = mass(t, ())
            M = mass(t, ((u, 1 - w[x][t]),))
            old_t = mass(t, ((u, w[x][t] ^ (h // 2)),))
            comp, full_s, bina, era, dis, dinv, eun, eun2, etg, efu = [], [], [], [], [], [], [], [], [], []
            bj = w[u][j] ^ w[x][j]
            for y in dest:
                gy = mass(k, ((y, w[z][k]),))
                ey = mass(g, ((y, 1 - w[z][g]),))
                uy = mass(g, ((y, 1 - w[z][g]), (u, w[x][g])))
                comp.append(gy * (ey - uy if b else uy))
                full_s.append(old_t * gy * (ey - uy if b else uy))
                bina.append(gy * (T * ey - M * uy))
                era.append(gy * ey)
                dis.append(gy * mass(j, ((y, 1 - w[z][j]),)))
                pg = uy if b == 0 else ey - uy
                pinv = ey - uy if b == 0 else uy
                dinv.append(gy * pinv)
                eun.append(gy * (uy if bj == 0 else ey - uy))
                eun2.append(gy * (uy if w[u][j] == w[x][g] else ey - uy))
                gke = mass(k, ((y, w[z][k]), (u, w[x][k] ^ b)))
                etg.append(gy * (pg + 5 * ey))
                efu.append(gy * pg + ey * gke + 4 * gy * ey)
            bit = argmax(comp)
            full_act = argmax(full_s)
            bina = argmax(bina)
            er = argmax(era)
            excl = max((i for i in range(8) if i != a), key=era.__getitem__)
            rule = a if b else excl
            dj = argmax(dis)
            exp = [bit, full_act, bina, er, a, rule]
            w_all = tuple(int(w[dest[i]][g] != w[z][g] and w[dest[i]][k] == w[z][k]) for i in range(8))
            act_mis += int(acts != exp)
            out_mis += int(outs != [w_all[i] for i in exp])
            dis_mis += int(rnull != dj or rctrl != dj or rnull != rctrl)
            agree += int(acts[0] == acts[1] and outs[0] == outs[1])
            wins = [w_all[i] for i in acts]
            for arm, act, win in zip(ARMS, acts, wins):
                c[arm] += win
                c["changed_" + arm] += int(acts[0] != act)
                c["gain_" + arm] += int(wins[0] > win)
                c["harm_" + arm] += int(wins[0] < win)
            c["failures"] += 1
            c["moved"] += b
            c["different"] += int(acts[0] != a)
            c["different_win"] += int(acts[0] != a and wins[0])
            c["transfer"] += int(wins[0] and not any(wins[2:]))
            c["null_changes"] += int(rnull != rctrl)
            ia = argmax(dinv)
            inv += w_all[ia]
            invch += int(ia != bit)
            unrel += w_all[argmax(eun)]
            unrelst += w_all[argmax(eun2)]
            etgt += w_all[argmax(etg)]
            efull += w_all[argmax(efu)]
            recs.append((seed, b, a, er, excl, g, k, t, j, rule, w_all))
            failures += 1
    trace_ok &= li == len(log)
    replayed[bank] = dict(c)
    records[bank] = recs
    extra[bank] = (inv, invch, unrel, unrelst, etgt, efull)
source_ok = source_i == len(sources)
counts_match = all(replayed[b] == counts[b] for b in BANKS)
replay_ok = (not (h_mis or row_mis or act_mis or out_mis or dis_mis)
             and trace_ok and source_ok and counts_match and agree == failures)


def table_for(recs, kf):
    t = {}
    for r in recs:
        p = kf(r)
        row = t.get(p)
        if row is None:
            row = [0] * 8
            t[p] = row
        wa = r[10]
        for i in range(8):
            row[i] += wa[i]
    return t


def best(row):
    return row.index(max(row))


def oracle_score(tab, recs, kf):
    tot, cache = 0, {}
    for r in recs:
        p = kf(r)
        act = cache.get(p)
        if act is None:
            act = best(tab[p])
            cache[p] = act
        tot += r[10][act]
    return tot


def cross_score(tab, recs, kf, has_e=False):
    tot, cache = 0, {}
    for r in recs:
        p = kf(r)
        if p in cache:
            act = cache[p]
        elif p in tab:
            act = best(tab[p])
            cache[p] = act
        else:
            act = r[3] if has_e else 0
        tot += r[10][act]
    return tot


def loso_score(recs, kf, has_e=False):
    tot, bys = {}, {}
    for r in recs:
        p = kf(r)
        key = (r[0], p)
        wa = r[10]
        row = tot.get(p)
        if row is None:
            row = [0] * 8
            tot[p] = row
        sr = bys.get(key)
        if sr is None:
            sr = [0] * 8
            bys[key] = sr
        for i in range(8):
            row[i] += wa[i]
            sr[i] += wa[i]
    ans, cache = 0, {}
    for r in recs:
        key = (r[0], kf(r))
        act = cache.get(key)
        if act is None:
            row = [tot[key[1]][i] - bys[key][i] for i in range(8)]
            act = best(row) if max(row) > 0 else (r[3] if has_e else 0)
            cache[key] = act
        ans += r[10][act]
    return ans


SPECS = [
    ("b", lambda r: (r[1],), False),
    ("b_a", lambda r: (r[1], r[2]), False),
    ("b_e", lambda r: (r[1], r[3]), True),
    ("b_a_e", lambda r: (r[1], r[2], r[3]), True),
    ("b_a_q", lambda r: (r[1], r[2], r[4]), False),
    ("b_a_e_q", lambda r: (r[1], r[2], r[3], r[4]), True),
    ("b_a_e_q_gk", lambda r: (r[1], r[2], r[3], r[4], r[5], r[6]), True),
]
panelC = {}
for bank in BANKS:
    recs = records[bank]
    v = replayed[bank]
    bit = v["bit"]
    other = records["far84" if bank == "near84" else "near84"]
    outC = {
        "bit": bit,
        "compass_rivals": {a: v[a] for a in ("binary", "erase", "repeat", "rule")},
        "gains_vs_compass_rivals": {a: bit - v[a] for a in ("binary", "erase", "repeat", "rule")},
        "loso": {}, "cross_panel": {}, "oracle_ceiling": {},
    }
    cands = []
    for name, kf, has_e in SPECS:
        t_this = table_for(recs, kf)
        t_other = table_for(other, kf)
        lv = loso_score(recs, kf, has_e)
        cv = cross_score(t_other, recs, kf, has_e)
        ov = oracle_score(t_this, recs, kf)
        outC["loso"][name] = lv
        outC["cross_panel"][name] = cv
        outC["oracle_ceiling"][name] = ov
        cands.append((lv, name + "_loso"))
        cands.append((cv, name + "_cross_panel"))
    mx = max(val for val, _ in cands)
    mname = sorted(n for val, n in cands if val == mx)[0]
    outC["strongest_simple_rival"] = {
        "name": mname, "value": mx,
        "bit_minus_value": bit - mx, "bit_holds_mue": bit - mx > MUE,
    }
    omx = max(outC["oracle_ceiling"].values())
    oname = sorted(n for n, val in outC["oracle_ceiling"].items() if val == omx)[0]
    outC["oracle_ceiling_best"] = {"name": oname, "value": omx, "bit_minus_value": bit - omx}
    panelC[bank] = outC

panelA, panelD, panelE = {}, {}, {}
for bank in BANKS:
    v = replayed[bank]
    panelA[bank] = {
        "failures": v["failures"], "sources": v["sources"],
        "bit": v["bit"], "full": v["full"], "binary": v["binary"],
        "erase": v["erase"], "repeat": v["repeat"], "rule": v["rule"],
        "gains": {a: v["bit"] - v[a] for a in ("rule", "binary", "erase", "repeat")},
        "moved": v["moved"], "transfer": v["transfer"],
        "changed_bit": v["changed_bit"], "changed_full": v["changed_full"],
        "null_changes": v["null_changes"],
    }
    inv, invch, unrel, unrelst, etgt, efull = extra[bank]
    ng_arm = max(("binary", "erase", "repeat"), key=lambda a: v[a])
    ng = v[ng_arm]
    sv = panelC[bank]["strongest_simple_rival"]["value"]
    panelD[bank] = {
        "inverted_bit_repairs": inv, "original_bit_repairs": v["bit"],
        "delta_vs_original_bit": inv - v["bit"], "changed_actions": invch,
        "best_no_guard_bit_baseline": {"arm": ng_arm, "value": ng},
        "delta_vs_best_no_guard_bit": inv - ng,
        "compass_rule_baseline": v["rule"], "delta_vs_compass_rule": inv - v["rule"],
        "erase_baseline": v["erase"], "delta_vs_erase": inv - v["erase"],
        "strongest_simple_rival_value": sv,
        "delta_vs_strongest_simple_rival": inv - sv,
        "delta_vs_best_baseline": inv - max(ng, sv),
    }
    b0, bb = v["erase"], v["binary"]
    panelE[bank] = {
        "unknown_mapping_uniform_average": efull,
        "unknown_mapping_delta_vs_binary_no_source": efull - bb,
        "unknown_mapping_delta_vs_erase_no_source": efull - b0,
        "unknown_mapping_delta_vs_compass_rule": efull - v["rule"],
        "unknown_target_only_uniform_average": etgt,
        "unknown_target_delta_vs_binary_no_source": etgt - bb,
        "unknown_target_delta_vs_erase_no_source": etgt - b0,
        "unrelated_lamp_change_bit_replacement": unrel,
        "unrelated_change_delta_vs_binary_no_source": unrel - bb,
        "unrelated_change_delta_vs_erase_no_source": unrel - b0,
        "unrelated_lamp_state_replacement": unrelst,
        "unrelated_state_delta_vs_binary_no_source": unrelst - bb,
        "unrelated_state_delta_vs_erase_no_source": unrelst - b0,
        "failure_only_no_source_baseline": b0,
        "binary_no_source_baseline": bb,
        "compass_rule_baseline": v["rule"],
    }

gains_ok = all(panelA[b]["gains"]["rule"] > MUE for b in BANKS)
rivals_ok = all(panelA[b]["bit"] > max(panelA[b][a] for a in ("binary", "erase", "repeat", "rule")) for b in BANKS)
A_ok = pairs_sha_ok and plan_sha_ok and replay_ok and agree == failures and gains_ok and rivals_ok
C_ok = all(panelC[b]["strongest_simple_rival"]["bit_minus_value"] > MUE for b in BANKS)
D_pin = all(panelD[b]["inverted_bit_repairs"] - replayed[b]["rule"] <= MUE for b in BANKS)
E_keys = ("unknown_mapping_uniform_average", "unknown_target_only_uniform_average",
          "unrelated_lamp_change_bit_replacement", "unrelated_lamp_state_replacement")
E_pin = all(max(panelE[b][k] for k in E_keys) - replayed[b]["rule"] <= MUE for b in BANKS)
verdict = "SUPPORTED_WITH_EXACT_BOUNDARIES" if (A_ok and lean_ok and C_ok and D_pin and E_pin) else "VULNERABILITY_FOUND"
out = {
    "research_gate": "diagnostic independent adversarial audit of registered lane compass-semiosis/007",
    "audit_verdict": verdict,
    "A_integrity_and_from_scratch_replay": {
        "pairs_sha256": pairs_sha, "expected_sha256": E_SHA,
        "result_sha256": result.get("sha256"),
        "pairs_sha256_matches": pairs_sha_ok, "plan_sha256_matches": plan_sha_ok,
        "full_vs_one_guard_bit_agreement": {"matched": agree, "total": failures, "all_agree": agree == failures},
        "replay_counts_equal": counts_match,
        "replay_mismatches": {"h": h_mis, "row": row_mis, "action": act_mis, "outcome": out_mis, "disjoint": dis_mis},
        "source_rows": len(sources), "trace_failure_rows": failures,
        "trace_lengths_ok": trace_ok, "source_length_ok": source_ok,
        "negative_control": {
            "disjoint_choice_mismatches": dis_mis,
            "null_changes_total": sum(replayed[b]["null_changes"] for b in BANKS),
            "zero_change": dis_mis == 0 and all(replayed[b]["null_changes"] == 0 for b in BANKS),
        },
        "panels": panelA, "mue": MUE, "gains_over_compass_rule_exceed_mue": gains_ok,
    },
    "B_lean_proof_hygiene": {
        "forbidden_tokens_checked": ["sorry", "admit", "axiom", "unsafe"],
        "forbidden_found": forbidden, "theorem_lemma_names": thms,
        "theorem_count": len(thms), "ok": lean_ok,
    },
    "C_exhaustive_simple_rival_search": {
        "observable_features": "b=h&1, a=source action, e=no-source erased argmax, q=excluded alternative; role oracle adds g,k",
        "method": "exact per-pattern maximization over all deterministic mappings; LOSO and cross-panel are non-peeking; oracle is in-sample ceiling",
        "strongest_simple_holds_mue": C_ok, "panels": panelC,
    },
    "D_guard_bit_inversion": {"boundary_pinned": D_pin, "panels": panelD},
    "E_unknown_shared_lamp": {"boundary_pinned": E_pin, "panels": panelE},
}
text = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
OUT.write_text(text + "\n", encoding="ascii")
print(text)
