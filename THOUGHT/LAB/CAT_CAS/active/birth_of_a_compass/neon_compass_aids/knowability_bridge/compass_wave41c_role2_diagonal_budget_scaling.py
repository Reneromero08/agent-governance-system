"""FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave41c_role2_diagonal_budget_scaling.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: HORMIGUA-20261215021635 budget-matched diagonal-aware survey comparison on finite Mealy laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: budget-matched finite oracle comparison diagnosing Reader 12 4x4 pilot ceiling
Research-Gate: diagnostic budget-matched diagonal-aware survey comparison on finite Mealy transfer laws
"""
import hashlib, json, os, random, subprocess, sys
from pathlib import Path

BUDGETS = (4, 8, 12, 16, 32)
NS = (8, 12, 16)
SEED = 41017
RG = "diagnostic budget-matched diagonal-aware survey comparison on finite Mealy transfer laws"
READER_REL = "../../self_expanding_compass/learning_what_to_remember"
ARMS = ("frozen_reader12_learned", "diagonal_sweep_simple", "pair_sweep_simple", "diagonal_first_then_reader12", "prior_p0", "rollback", "overclaim")
CHILD = r'''
import sys, os, json
sys.path.insert(0, os.getcwd()); out = {"ok": False, "results": []}
try:
    import certify, inference, messages
    got = certify.twelve(); reader = got[1] if isinstance(got, (tuple, list)) and len(got) >= 2 else got
    veto, packing, planner = reader[-3:]; req = json.loads(sys.stdin.read())
    for item in req.get("requests", []):
        n = int(item["n"]); mat = item["mat"]; cap = int(item["survey_cap"]); budget = int(item["oracle_budget"]); seed = int(item["seed"]); calls = [0]; attempted = [0]
        def ask(i, j, mat=mat, n=n, budget=budget, calls=calls, attempted=attempted):
            attempted[0] += 1; i = int(i); j = int(j)
            if calls[0] >= budget: return 0
            calls[0] += 1
            return int(mat[i][j]) if 0 <= i < n and 0 <= j < n else 0
        try:
            r = inference.survey(n, ask, cap, seed, planner, "learned"); pos = list(r.get("positive", [0] * n))
            if len(pos) < n: pos = pos + [0] * (n - len(pos))
            pb = max(1, 1 << max(0, n.bit_length() - 2)); plan = messages.policy(pos, n, veto, packing, pb, "new")
            diag = [i for i in range(n) if ((int(pos[i]) >> i) & 1)]; off = [[i, j] for i in range(n) for j in range(n) if i != j and ((int(pos[i]) >> j) & 1)]
            ranks = plan.get("ranks") if isinstance(plan, dict) else None; codes = plan.get("codes") if isinstance(plan, dict) else None
            out["results"].append({"id": item["id"], "oracle_calls": calls[0], "attempted": attempted[0], "reported_paid": int(r.get("paid", 0)), "reported_derived": int(r.get("derived", 0)), "reported_unseen": int(r.get("unseen", 0)), "diag": diag, "offdiag": off, "policy_ranks": len(ranks) if hasattr(ranks, "__len__") else -1, "policy_codes": len(codes) if hasattr(codes, "__len__") else -1})
        except Exception as e:
            out["results"].append({"id": item.get("id"), "error": type(e).__name__ + ": " + str(e)[:200], "oracle_calls": calls[0], "attempted": attempted[0]})
    out["ok"] = True
except Exception as e:
    out["error"] = type(e).__name__ + ": " + str(e)[:300]
sys.stdout.write(json.dumps(out, sort_keys=True, separators=(",", ":")))
'''

def tree_sha(root):
    root = Path(root).resolve(); h = hashlib.sha256(); files = [p for p in root.rglob("*") if p.is_file() or p.is_symlink()]
    for p in sorted(files, key=lambda q: q.relative_to(root).as_posix()):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink(): h.update(b"L" + rel.encode("utf-8") + b"\0" + os.readlink(p).encode("utf-8") + b"\0")
        else: h.update(b"F" + rel.encode("utf-8") + b"\0"); h.update(p.read_bytes()); h.update(b"\0")
    return h.hexdigest()

def trace(world, word):
    d, o = world; s = 0; r = []
    for b in word: r.append(o[s][b]); s = d[s][b]
    return tuple(r)

def make_probes(n):
    L = 3 if n <= 8 else 4; allw = [tuple((x >> (L - 1 - k)) & 1 for k in range(L)) for x in range(1 << L)]
    if n == len(allw): return allw
    if n > len(allw): raise RuntimeError("not enough probes")
    idx = sorted({(k * (len(allw) - 1)) // (n - 1) for k in range(n)})
    return [allw[i] for i in (idx if len(idx) == n else range(n))]

def trie_world(L, seed):
    rng = random.Random(seed)
    n_trie = (1 << L) - 1
    u = n_trie
    d = []
    for q in range(n_trie):
        if 2 * q + 2 < n_trie:
            d.append((2 * q + 1, 2 * q + 2))
        else:
            d.append((0, 0))
    d.append((u, u))
    o = tuple(tuple(rng.randrange(2) for _ in range(2)) for _ in range(n_trie + 1))
    return tuple(d), o

def terminal_edge(word):
    q = 0
    for b in word[:-1]:
        q = 2 * q + 1 + b
    return (q << 1) | word[-1]

def find_unique_delta(probes, targets, seed, max_tries=1):
    L = len(probes[0])
    d, o = trie_world(L, seed)
    edges = [terminal_edge(probes[t]) for t in targets]
    return d, o, edges

def flip_edge(world, edge):
    d, o = world; q = edge >> 1; b = edge & 1; oo = [list(r) for r in o]; oo[q][b] ^= 1
    return d, tuple(tuple(r) for r in oo)

def unreachable_worlds(count, seed, L=3):
    d, o = trie_world(L, seed)
    u = len(d) - 1
    worlds = [(d, o)]
    for w in range(1, count):
        d2 = [list(r) for r in d]; o2 = [list(r) for r in o]
        d2[u][0] = (d2[u][0] + w) % len(d); d2[u][1] = (d2[u][1] + w) % len(d)
        o2[u][0] ^= (w & 1); o2[u][1] ^= ((w >> 1) & 1)
        if d2 == [list(r) for r in d] and o2 == [list(r) for r in o]:
            o2[u][0] ^= 1
        worlds.append((tuple(tuple(r) for r in d2), tuple(tuple(r) for r in o2)))
    return worlds

def compat(traces):
    m = len(traces); n = len(traces[0]); mat = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if len({(traces[w][i], traces[w][j]) for w in range(m)}) == m: mat[i][j] = 1
    return mat

def build_2world(n):
    probes = make_probes(n); tasks = []
    for k in range(18):
        s = 1 + ((k + (n - 2)) % (n - 1)); d, o, edges = find_unique_delta(probes, (s,), SEED + n * 1000 + k)
        a = (d, o); b = flip_edge(a, edges[0]); tr = [[trace(w, p) for p in probes] for w in (a, b)]; mat = compat(tr)
        if mat[0][0] != 0 or mat[s][s] != 1 or sum(mat[i][i] for i in range(n)) != 1: raise RuntimeError("bad separable matrix")
        tasks.append({"id": f"n{n}_sep{k:02d}_s{s}", "n": n, "mat": mat, "traces": tr, "actual": k % 2, "separable": True, "kind": "separable"})
    for k in range(6):
        ws = unreachable_worlds(2, SEED + n * 7000 + k, len(probes[0])); tr = [[trace(w, p) for p in probes] for w in ws]; mat = compat(tr)
        if any(mat[i][j] for i in range(n) for j in range(n)): raise RuntimeError("indistinguishable pair separated")
        tasks.append({"id": f"n{n}_ind{k:02d}", "n": n, "mat": mat, "traces": tr, "actual": k % 2, "separable": False, "kind": "indistinguishable_unreachable_D"})
    return probes, tasks

def build_3world():
    n = 8; probes = make_probes(n); tasks = []
    for k in range(12):
        i = 1 + (k % 7); off = 1 + (k % 6); j = 1 + ((i - 1 + off) % 7); d, o, edges = find_unique_delta(probes, (i, j), SEED + 30000 + k)
        base = (d, o); ws = (base, flip_edge(base, edges[0]), flip_edge(base, edges[1])); tr = [[trace(w, p) for p in probes] for w in ws]; mat = compat(tr)
        diag = [x for x in range(n) if mat[x][x]]; pos = sorted({tuple(sorted((a, b))) for a in range(n) for b in range(n) if a != b and mat[a][b]})
        if diag or pos != [tuple(sorted((i, j)))]: raise RuntimeError("bad pair-needed matrix")
        tasks.append({"id": f"3w_pair{k:02d}_{i}_{j}", "n": n, "mat": mat, "traces": tr, "actual": k % 3, "separable": True, "kind": "pair_needed_offdiag", "pair": [i, j]})
    for k in range(4):
        ws = unreachable_worlds(3, SEED + 37000 + k); tr = [[trace(w, p) for p in probes] for w in ws]; mat = compat(tr)
        if any(mat[i][j] for i in range(n) for j in range(n)): raise RuntimeError("indistinguishable triple separated")
        tasks.append({"id": f"3w_ind{k:02d}", "n": n, "mat": mat, "traces": tr, "actual": k % 3, "separable": False, "kind": "indistinguishable_unreachable_D"})
    return probes, tasks

def run_reader(requests):
    root = Path(__file__).resolve().parent; reader_dir = (root / READER_REL).resolve()
    if not reader_dir.is_dir(): raise RuntimeError("Reader12 dir missing: " + str(reader_dir))
    before = tree_sha(reader_dir); payload = json.dumps({"requests": requests}, sort_keys=True, separators=(",", ":")).encode("ascii")
    scr_tmp = root.parents[6] / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave41c_child_tmp"
    scr_tmp.mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(scr_tmp)}
    cp = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD], cwd=str(reader_dir), env=env, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    after = tree_sha(reader_dir)
    if cp.returncode != 0: raise RuntimeError("Reader12 subprocess failed: " + cp.stderr.decode("utf-8", "replace")[:300])
    try: data = json.loads(cp.stdout.decode("ascii"))
    except Exception: raise RuntimeError("Reader12 emitted bad JSON: " + cp.stdout.decode("utf-8", "replace")[:200])
    if not data.get("ok"): raise RuntimeError("Reader12 error: " + str(data.get("error")))
    if before != after: raise RuntimeError("Reader12 dir changed during read-only survey")
    return data["results"], {"reader12_dir_sha256_before": before, "reader12_dir_sha256_after": after, "reader12_dir_unchanged": before == after, "reader12_rel": READER_REL, "reader12_read_only_subprocess": True}

def survey_selection(res, n):
    if res.get("error"): raise RuntimeError("survey error: " + str(res["error"]))
    diag = sorted(set(int(x) for x in res.get("diag", [])))
    if diag: return {"probe": diag[0], "pair": None, "source": "diag_positive"}
    off = sorted({tuple(sorted((int(a), int(b)))) for a, b in res.get("offdiag", []) if int(a) != int(b)})
    if off: return {"probe": None, "pair": [off[0][0], off[0][1]], "source": "offdiag_pair"}
    return {"probe": None, "pair": None, "source": "no_positive"}

def evaluate(task, sel):
    probe = sel.get("probe"); pair = sel.get("pair"); tr = task["traces"]; a = task["actual"]; m = len(tr)
    if probe is None and pair is None: return ("missed_separation" if task["separable"] else "correct_abstain"), None
    if pair is not None:
        i, j = int(pair[0]), int(pair[1]); obs = (tr[a][i], tr[a][j]); cand = [w for w in range(m) if (tr[w][i], tr[w][j]) == obs]
    else:
        i = int(probe); obs = tr[a][i]; cand = [w for w in range(m) if tr[w][i] == obs]
    return ("correct_identify", cand[0]) if len(cand) == 1 else (("missed_separation" if task["separable"] else "correct_abstain"), None)

def diag_phase(mat, B):
    n = len(mat); calls = 0
    for i in range(min(n, B)):
        calls += 1
        if mat[i][i] == 1: return {"probe": i, "calls": calls, "remaining": 0, "remaining_total": B - calls}
    return {"probe": None, "calls": calls, "remaining": max(0, B - calls)}

def pair_sweep_phase(mat, B):
    n = len(mat); calls = 0
    for i in range(n):
        for j in range(i + 1, n):
            if calls >= B:
                return {"probe": None, "pair": None, "source": "no_positive"}, calls
            calls += 1
            if mat[i][j] == 1:
                return {"probe": None, "pair": [i, j], "source": "offdiag_pair"}, calls
    return {"probe": None, "pair": None, "source": "no_positive"}, calls

def blank():
    return {k: 0 for k in ("tasks", "separable", "indistinguishable", "correct_identify", "wrong_release", "lucky_guess", "correct_abstain", "missed_separation", "oracle_calls_total", "oracle_calls_max", "oracle_attempted_total", "oracle_denied_over_budget_total", "budget_violations", "positive_diag_selections", "positive_offdiag_selections", "survey_offdiag_observed", "survey_both_diag_and_offdiag", "survey_reported_paid_total", "policy_ranks_total", "policy_codes_total")}

w2 = {n: build_2world(n) for n in NS}; w3 = build_3world()
TASKS = {"2_world_single_probe": w2, "3_world_pair_needed": {8: w3}}
requests = []; req_meta = {}; phases = {}
for regime, by_n in TASKS.items():
    for n, (probes, tasks) in by_n.items():
        for ti, t in enumerate(tasks):
            tseed = SEED + n * 1000 + ti
            for B in BUDGETS:
                rid = f"f|{regime}|{n}|{t['id']}|{B}"
                requests.append({"id": rid, "n": n, "mat": t["mat"], "survey_cap": max(16, B), "oracle_budget": B, "seed": tseed}); req_meta[rid] = ("frozen", regime, n, ti, B)
                key = (regime, n, t["id"], B); ph = diag_phase(t["mat"], B); phases[key] = ph
                if ph["probe"] is None and ph["remaining"] > 0:
                    drid = f"d|{regime}|{n}|{t['id']}|{B}"
                    requests.append({"id": drid, "n": n, "mat": t["mat"], "survey_cap": max(16, ph["remaining"]), "oracle_budget": ph["remaining"], "seed": tseed}); req_meta[drid] = ("diagfirst", regime, n, ti, B)
reader_results, reader_meta = run_reader(requests); by_id = {r["id"]: r for r in reader_results}
if len(by_id) != len(requests): raise RuntimeError("Reader12 request/result count mismatch")

RESULTS = {}
for regime, by_n in TASKS.items():
    out_reg = {}
    for n, (probes, tasks) in by_n.items():
        out_n = {}
        for B in BUDGETS:
            agg = {a: blank() for a in ARMS}
            for ti, t in enumerate(tasks):
                key = (regime, n, t["id"], B); ph = phases[key]; choices = {}
                fr = by_id[f"f|{regime}|{n}|{t['id']}|{B}"]; choices["frozen_reader12_learned"] = (survey_selection(fr, n), int(fr["oracle_calls"]), fr)
                if ph["probe"] is not None:
                    ds = {"probe": ph["probe"], "pair": None, "source": "diag_positive"}
                    choices["diagonal_sweep_simple"] = (ds, ph["calls"], None); choices["diagonal_first_then_reader12"] = (ds, ph["calls"], None)
                else:
                    choices["diagonal_sweep_simple"] = ({"probe": None, "pair": None, "source": "no_positive"}, ph["calls"], None)
                    if ph["remaining"] > 0:
                        dr = by_id[f"d|{regime}|{n}|{t['id']}|{B}"]; choices["diagonal_first_then_reader12"] = (survey_selection(dr, n), ph["calls"] + int(dr["oracle_calls"]), dr)
                    else: choices["diagonal_first_then_reader12"] = ({"probe": None, "pair": None, "source": "no_positive"}, ph["calls"], None)
                choices["pair_sweep_simple"] = (*pair_sweep_phase(t["mat"], B), None)
                choices["prior_p0"] = ({"probe": 0, "pair": None, "source": "prior"}, 0, None); choices["rollback"] = ({"probe": None, "pair": None, "source": "rollback"}, 0, None)
                for a in ARMS[:-1]:
                    sel, calls, res = choices[a]; ag = agg[a]; ag["tasks"] += 1; ag["separable"] += 1 if t["separable"] else 0; ag["indistinguishable"] += 0 if t["separable"] else 1
                    outcome, _ = evaluate(t, sel); ag[outcome] += 1; ag["oracle_calls_total"] += calls; ag["oracle_calls_max"] = max(ag["oracle_calls_max"], calls); ag["budget_violations"] += 1 if calls > B else 0
                    att = calls if res is None else (calls - int(res.get("oracle_calls", 0)) + int(res.get("attempted", 0)))
                    ag["oracle_attempted_total"] += att
                    ag["oracle_denied_over_budget_total"] += max(0, att - calls)
                    if sel["source"] == "diag_positive": ag["positive_diag_selections"] += 1
                    if sel["source"] == "offdiag_pair": ag["positive_offdiag_selections"] += 1
                    if res is not None:
                        ag["survey_reported_paid_total"] += int(res.get("reported_paid", 0)); ag["policy_ranks_total"] += int(res.get("policy_ranks", 0) or 0); ag["policy_codes_total"] += int(res.get("policy_codes", 0) or 0)
                        if res.get("offdiag"): ag["survey_offdiag_observed"] += 1
                        if res.get("offdiag") and res.get("diag"): ag["survey_both_diag_and_offdiag"] += 1
                ag = agg["overclaim"]; ag["tasks"] += 1; ag["separable"] += 1 if t["separable"] else 0; ag["indistinguishable"] += 0 if t["separable"] else 1; ag["wrong_release"] += 1; ag["lucky_guess"] += 1 if t["actual"] == 0 else 0
            out_n[str(B)] = agg
        out_reg[str(n)] = out_n
    RESULTS[regime] = out_reg

cmp2 = {}; agg2 = {a: 0 for a in ("diagonal_sweep_simple", "diagonal_first_then_reader12", "frozen_reader12_learned")}
for B in BUDGETS:
    row = {a: sum(RESULTS["2_world_single_probe"][str(n)][str(B)][a]["correct_identify"] for n in NS) for a in agg2}
    tie = row["diagonal_sweep_simple"] >= row["diagonal_first_then_reader12"] and row["diagonal_sweep_simple"] >= row["frozen_reader12_learned"]
    row["diagonal_ties_or_beats_both"] = tie
    for a in agg2: agg2[a] += row[a]
    cmp2[str(B)] = row
agg2_tie = agg2["diagonal_sweep_simple"] >= agg2["diagonal_first_then_reader12"] and agg2["diagonal_sweep_simple"] >= agg2["frozen_reader12_learned"]
any_tie = any(v["diagonal_ties_or_beats_both"] for v in cmp2.values()) or agg2_tie
verdict2 = "WITHHELD: diagonal_sweep_simple_ties_or_beats_learned_on_2world" if any_tie else "NOT_WITHHELD: learned_arms_exceed_diagonal_sweep_at_every_budget"

offdiag_detail = {}; frozen_beats_diag = False; pair_sweep_ties_or_beats_frozen = True
agg3 = {a: 0 for a in ("frozen_reader12_learned", "diagonal_first_then_reader12", "diagonal_sweep_simple", "pair_sweep_simple")}
for B in BUDGETS:
    row = {}
    for a in ARMS:
        r = RESULTS["3_world_pair_needed"]["8"][str(B)][a]
        row[a] = {k: r[k] for k in ("tasks", "separable", "indistinguishable", "correct_identify", "wrong_release", "lucky_guess", "correct_abstain", "missed_separation", "oracle_calls_total", "oracle_calls_max", "oracle_attempted_total", "oracle_denied_over_budget_total", "budget_violations", "positive_diag_selections", "positive_offdiag_selections", "survey_offdiag_observed")}
    for a in agg3: agg3[a] += row[a]["correct_identify"]
    if row["frozen_reader12_learned"]["correct_identify"] > row["diagonal_sweep_simple"]["correct_identify"]: frozen_beats_diag = True
    if row["frozen_reader12_learned"]["correct_identify"] > row["pair_sweep_simple"]["correct_identify"]: pair_sweep_ties_or_beats_frozen = False
    offdiag_detail[str(B)] = row
verdict3 = "WITHHELD: pair_sweep_simple_ties_or_beats_frozen_reader12_on_3world" if (agg3["pair_sweep_simple"] >= agg3["frozen_reader12_learned"] or pair_sweep_ties_or_beats_frozen) else "OFF_DIAGONAL_PAIR_GAIN_OVER_PAIR_SWEEP: frozen_reader12_learned_beats_pair_sweep_simple_on_3world"

over_wrong = 0; over_lucky = 0; over_ok = True
for regime, by_n in RESULTS.items():
    for n, by_b in by_n.items():
        for B, arms in by_b.items():
            oc = arms["overclaim"]; over_wrong += oc["wrong_release"]; over_lucky += oc["lucky_guess"]; over_ok = over_ok and oc["wrong_release"] > 0

payload = {
    "schema": "compass-wave41c-role2-diagonal-budget-scaling/v1",
    "research_gate": RG,
    "label": "diagnostic budget-matched equal-oracle-budget finite Mealy survey comparison",
    "verdict": {"2_world_single_probe": verdict2, "3_world_pair_needed": verdict3},
    "verdict_detail": {"2_world_single_probe": {"by_budget_correct_identify": cmp2, "aggregate_all_budgets": agg2, "aggregate_ties_or_beats": agg2_tie, "any_budget_ties_or_beats": any_tie}, "3_world_pair_needed": {"aggregate_all_budgets": agg3, "frozen_beats_diagonal_only": frozen_beats_diag, "pair_sweep_simple_ties_or_beats_every_budget": pair_sweep_ties_or_beats_frozen, "note": "frozen Reader 12 requires survey_cap>=16 for its 4x4 pilot; budgets B<16 deny excess calls and record oracle_denied_over_budget_total"}},
    "benchmark": {"budgets": list(BUDGETS), "n_values_2world": list(NS), "n_values_3world": [8], "seed": SEED, "forbidden_words": 0, "p0_never_separates": True, "zero_diagonal_positives_in_3world": True, "task_counts": {regime: {str(n): len(tasks) for n, (_, tasks) in by_n.items()} for regime, by_n in TASKS.items()}, "two_world_family": "18 separable sparse late-index single-probe separators spread across p1..p_{n-1} plus 6 planted unreachable-D matched pairs", "three_world_family": "12 off-diagonal-only pair-needed tasks plus 4 planted unreachable-D indistinguishable triples at n=8"},
    "reader12_probe": reader_meta,
    "offdiag_pair_needed": {"n": 8, "tasks": 16, "pair_needed_tasks": 12, "indistinguishable_tasks": 4, "by_budget": offdiag_detail},
    "overclaim_control": {"triggered": over_ok, "wrong_release_total": over_wrong, "lucky_guess_total": over_lucky},
    "results": RESULTS,
}
text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
out_path = Path(__file__).resolve().parent / "compass_wave41c_role2_diagonal_budget_scaling_results.json"
out_path.write_text(text, encoding="ascii")
sys.stdout.write(text)
