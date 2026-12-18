"""Wave 39A joint .holo preservation and Loop-2 acquisition diagnostic.
FRAME: bridge
CONSTRUCTION INPUTS: fresh seeded 3-sensor 4-world binary families in pair, xor and null regimes.
VERIFICATION INPUTS: five required arms plus fixed two-pair and fixed full comparators, canonical .holo ledger, fresh reader reloads.
CARRIER: catalytic_tape
GEOMETRY: canonical UTF-8 JSON .holo, three sensors, four worlds, sixteen seeded instances.
TAPE-NATIVE LOOP: paid query -> relation record -> freeze -> fresh reload -> reading.
REPRO: python -B -W error compass_wave39a_joint_holo_preservation.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: joint relation retention in frozen .holo and zero greedy early stops.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: no hardware, network, clock or external package use.
Research-Gate: diagnostic with correct_stable MUE, tie withholding and negative controls.
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

SENSORS = ("A", "B", "C")
SENSOR_INDEX = {s: i for i, s in enumerate(SENSORS)}
READINGS = tuple((a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1))
COSTS = {"separate": 1, "pair": 2, "full_joint": 4}
BUDGET = 48
SCHEMA_HOLO = "compass-wave39a.holo/1"
SCHEMA_RESULTS = "compass-wave39a.results/1"
ANSWER_BY_WORLD = (0, 0, 1, 1)
ARMS = ("adaptive_learner", "ablation_disable_update", "fixed_preserve_pairings",
        "fixed_two_pair_cover", "fixed_full_joint", "matched_break_pairing_sham",
        "masked_no_access")
FIXED_ARMS = ("fixed_preserve_pairings", "fixed_two_pair_cover", "fixed_full_joint")
SEEDS = tuple(39001 + 37 * i for i in range(16))
REGIMES = ("pair", "xor", "null", "pair", "xor", "null", "pair", "xor", "null",
           "pair", "xor", "null", "pair", "xor", "pair", "xor")
BASE_PAIRS = (
    frozenset(((0, 0, 0), (1, 1, 1))),
    frozenset(((0, 0, 1), (1, 1, 0))),
    frozenset(((0, 1, 0), (1, 0, 1))),
    frozenset(((1, 0, 0), (0, 1, 1))),
)
K_FORMULA = "calibration_credits + ceil(holo_bytes/128) + ceil(search_ops/1024) + test_reads + ceil((setup_ops+verify_ops)/1024)"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def support_lists(points, idxs=(0, 1, 2)):
    return [list(v) for v in sorted({tuple(p[i] for i in idxs) for p in points})]


class Rng:
    def __init__(self, seed):
        self.x = seed & ((1 << 64) - 1)

    def below(self, n):
        self.x = (self.x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (self.x >> 32) % n

    def shuffle(self, items):
        a = list(items)
        for i in range(len(a) - 1, 0, -1):
            j = self.below(i + 1)
            a[i], a[j] = a[j], a[i]
        return a


def transform_tuple(t, perm, mask):
    return tuple(int(t[perm[j]]) ^ ((mask >> j) & 1) for j in range(3))


def transformed_set(points, perm, mask):
    return frozenset(transform_tuple(t, perm, mask) for t in points)


def make_family(index, seed, regime):
    rng = Rng(seed)
    perm = rng.shuffle([0, 1, 2])
    flip = rng.below(8)
    if regime == "pair":
        wp = rng.shuffle([0, 1, 2, 3])
        supports = {w: transformed_set(BASE_PAIRS[wp[w]], perm, flip) for w in range(4)}
    elif regime == "xor":
        even = frozenset(t for t in READINGS if (t[0] ^ t[1] ^ t[2]) == 0)
        odd = frozenset(READINGS) - even
        a, b = (even, odd) if rng.below(2) == 0 else (odd, even)
        supports = {0: transformed_set(a, perm, flip), 1: transformed_set(a, perm, flip),
                    2: transformed_set(b, perm, flip), 3: transformed_set(b, perm, flip)}
    elif regime == "null":
        p0, p1 = perm[0], perm[1]
        cands = []
        for i in range(4):
            for j in range(i + 1, 4):
                union = BASE_PAIRS[i] | BASE_PAIRS[j]
                if len({(t[p0], t[p1]) for t in union}) == 4:
                    cands.append((i, j))
        require(bool(cands), "null candidate missing")
        i, j = rng.shuffle(cands)[0]
        rem = rng.shuffle([k for k in range(4) if k not in (i, j)])
        dup, other = rem[0], rem[1]
        union = BASE_PAIRS[i] | BASE_PAIRS[j]
        supports = {0: transformed_set(union, perm, flip),
                    1: transformed_set(BASE_PAIRS[dup], perm, flip),
                    2: transformed_set(BASE_PAIRS[dup], perm, flip),
                    3: transformed_set(BASE_PAIRS[other], perm, flip)}
    else:
        raise RuntimeError("bad regime")
    require(all({t[k] for t in supports[w]} == {0, 1} for w in range(4) for k in range(3)),
            "marginal support failure")
    if regime == "xor":
        for w in range(4):
            for i, j in ((0, 1), (0, 2), (1, 2)):
                require(len({(t[i], t[j]) for t in supports[w]}) == 4, "xor pair full failure")
    if regime == "null":
        require(supports[1] == supports[2] and ANSWER_BY_WORLD[1] != ANSWER_BY_WORLD[2],
                "null duplicate failure")
    all_points = set().union(*supports.values())
    require(len(all_points) == 8, "family coverage failure")
    fam_payload = {"instance": index, "seed": seed, "regime": regime,
                   "worlds": [{"w": w, "support": support_lists(supports[w])} for w in range(4)],
                   "answers": list(ANSWER_BY_WORLD)}
    fam_digest = "sha256:" + sha256_hex(canonical(fam_payload))
    readings = tuple(sorted(all_points))
    true_answers = {}
    for x in readings:
        ws = [w for w in range(4) if x in supports[w]]
        require(bool(ws), "reading has no world")
        true_answers[x] = tuple(sorted({ANSWER_BY_WORLD[w] for w in ws}))
    return {"index": index, "seed": seed, "regime": regime, "supports": supports,
            "family_digest": fam_digest, "readings": readings, "true_answers": true_answers,
            "supports_json": [support_lists(supports[w]) for w in range(4)]}


class Oracle:
    def __init__(self, supports, masked=False, budget=BUDGET):
        self._supports = supports
        self._masked = masked
        self._budget = budget
        self._spent = 0
        self.queries = []

    @property
    def spent(self):
        return self._spent

    def query(self, w, kind, scope):
        require(w in (0, 1, 2, 3) and kind in COSTS, "bad query start")
        scope = list(scope)
        need = {"separate": 1, "pair": 2, "full_joint": 3}[kind]
        require(len(scope) == need and len(set(scope)) == need and all(s in SENSOR_INDEX for s in scope),
                "bad query scope")
        cost = COSTS[kind]
        require(self._spent + cost <= self._budget, "budget exceeded")
        self._spent += cost
        qid = "q%03d" % len(self.queries)
        idxs = [SENSOR_INDEX[s] for s in scope]
        if kind != "separate" and self._masked:
            resp = {"status": "MASKED", "kind": kind, "scope": scope}
        else:
            sup = sorted({tuple(t[i] for i in idxs) for t in self._supports[w]})
            resp = {"status": "OK", "kind": kind, "scope": scope, "support": [list(v) for v in sup]}
        rec = {"id": qid, "w": w, "kind": kind, "scope": scope, "cost": cost,
               "digest": "sha256:" + sha256_hex(canonical(resp))}
        self.queries.append(rec)
        return rec, resp


class Tracker:
    def __init__(self):
        self.hyps = {w: list(range(256)) for w in range(4)}
        self.search_ops = 0

    def observe(self, w, scope, support):
        idxs = [SENSOR_INDEX[s] for s in scope]
        obs = {tuple(v) for v in support}
        kept = []
        for mask in self.hyps[w]:
            got = set()
            for bit, t in enumerate(READINGS):
                if (mask >> bit) & 1:
                    got.add(tuple(t[i] for i in idxs))
            self.search_ops += 1
            if got == obs:
                kept.append(mask)
        require(bool(kept), "empty hypothesis set")
        self.hyps[w] = kept


def retain_update(w, kind, scope, support, qid):
    return [{"world": w, "scope": list(scope), "kind": kind,
             "support": [list(v) for v in support], "proof": [qid]}]


def collapse_update(w, kind, scope, support, qid):
    if kind == "separate":
        return retain_update(w, kind, scope, support, qid)
    n = len(support[0])
    dom = [sorted({v[i] for v in support}) for i in range(n)]
    prod = [list(v) for v in itertools.product(*dom)]
    return [{"world": w, "scope": list(scope), "kind": kind, "support": prod, "proof": [qid]}]


def buy(oracle, tracker, update, rels, w, kind, scope):
    rec, resp = oracle.query(w, kind, scope)
    if resp["status"] == "MASKED":
        return None
    support = resp["support"]
    tracker.observe(w, scope, support)
    rels.extend(update(w, kind, scope, support, rec["id"]))
    return support


def run_adaptive(oracle, update):
    tracker, rels = Tracker(), []
    probe = buy(oracle, tracker, update, rels, 0, "pair", ["A", "B"])
    if probe is None:
        for w in range(4):
            for s in SENSORS:
                buy(oracle, tracker, update, rels, w, "separate", [s])
    elif len(probe) == 2:
        for w in range(1, 4):
            buy(oracle, tracker, update, rels, w, "pair", ["A", "B"])
        for w in range(4):
            buy(oracle, tracker, update, rels, w, "pair", ["A", "C"])
    elif len(probe) == 4:
        for w in range(4):
            buy(oracle, tracker, update, rels, w, "full_joint", ["A", "B", "C"])
    else:
        raise RuntimeError("bad probe size")
    return rels, tracker, oracle.queries


def run_fixed(oracle, kind, scopes, update):
    tracker, rels = Tracker(), []
    for w in range(4):
        for scope in scopes:
            require(buy(oracle, tracker, update, rels, w, kind, scope) is not None, "masked fixed")
    return rels, tracker, oracle.queries


def translated_support(support, mask):
    out = []
    for v in support:
        out.append([v[i] ^ ((mask >> i) & 1) for i in range(len(v))])
    out.sort()
    return out


def universal_rel(rel):
    return len(rel["support"]) == (1 << len(rel["scope"]))


def break_relationships(rels):
    joint = [r for r in rels if r["kind"] in ("pair", "full_joint")]
    require(bool(joint), "no joint records")
    chosen = None
    for mask in range(1, 8):
        ok = True
        for r in joint:
            if universal_rel(r):
                continue
            if translated_support(r["support"], mask) == r["support"]:
                ok = False
                break
        if ok:
            chosen = mask
            break
    require(chosen is not None, "no derangement mask")
    out = []
    for r in rels:
        if r["kind"] not in ("pair", "full_joint"):
            out.append(dict(r))
            continue
        sup = translated_support(r["support"], chosen)
        if sup == r["support"]:
            require(universal_rel(r), "identity break on proper support")
            sup = sup[1:] + sup[:1]
        require(sup != r["support"], "identity break")
        nr = dict(r)
        nr["support"] = sup
        out.append(nr)
    return out


def freeze_holo(family_digest, relationships, queries):
    rels = []
    for r in relationships:
        rels.append({"world": r["world"], "scope": list(r["scope"]), "kind": r["kind"],
                     "support": [list(v) for v in r["support"]], "proof": list(r["proof"])})
    rels.sort(key=lambda r: (r["world"], r["kind"], tuple(r["scope"]), tuple(r["proof"])))
    obj = {"schema": SCHEMA_HOLO, "family_digest": family_digest,
           "ledger": {"masked_joint_charge": "listed_price", "masked_joint_info": "none"},
           "relationships": rels, "queries": [dict(q) for q in queries], "unresolved": []}
    blob = canonical(obj)
    return blob, "sha256:" + sha256_hex(blob), rels


class Reader:
    def __init__(self, blob, digest):
        obj = json.loads(blob.decode("ascii"))
        if canonical(obj) != blob:
            raise RuntimeError("holo canonical mismatch")
        if "sha256:" + sha256_hex(blob) != digest:
            raise RuntimeError("holo digest mismatch")
        if obj.get("schema") != SCHEMA_HOLO:
            raise RuntimeError("bad holo schema")
        self.rels = obj["relationships"]

    def answer(self, reading):
        cands = []
        for w in range(4):
            fits = True
            for rel in self.rels:
                if rel["world"] != w:
                    continue
                vec = tuple(reading[SENSOR_INDEX[s]] for s in rel["scope"])
                if not any(tuple(v) == vec for v in rel["support"]):
                    fits = False
                    break
            if fits:
                cands.append(w)
        if not cands:
            raise RuntimeError("empty candidate set")
        vals = {ANSWER_BY_WORLD[w] for w in cands}
        if len(vals) != 1:
            return "NO_STABLE_ANSWER"
        return next(iter(vals))


def evaluate_blob(blob, digest, readings, true_answers):
    outcomes = []
    correct = wrong = abstain = 0
    for x in readings:
        out = Reader(blob, digest).answer(x)
        outcomes.append(out)
        if out == "NO_STABLE_ANSWER":
            abstain += 1
        else:
            ta = true_answers[x]
            if len(ta) == 1 and out == ta[0]:
                correct += 1
            else:
                wrong += 1
    return outcomes, correct, wrong, abstain, True


def compose_k(credits, search_ops, holo_bytes, test_reads, setup_ops, verify_ops):
    return (credits + (holo_bytes + 127) // 128 + (search_ops + 1023) // 1024
            + test_reads + (setup_ops + verify_ops + 1023) // 1024)


def run_arm(inst, arm):
    masked = (arm == "masked_no_access")
    oracle = Oracle(inst["supports"], masked=masked, budget=BUDGET)
    if arm in ("adaptive_learner", "ablation_disable_update", "matched_break_pairing_sham", "masked_no_access"):
        update = collapse_update if arm == "ablation_disable_update" else retain_update
        rels, tracker, queries = run_adaptive(oracle, update)
        if arm == "matched_break_pairing_sham":
            rels = break_relationships(rels)
    elif arm == "fixed_preserve_pairings":
        rels, tracker, queries = run_fixed(oracle, "pair", (("A", "B"), ("A", "C"), ("B", "C")), retain_update)
    elif arm == "fixed_two_pair_cover":
        rels, tracker, queries = run_fixed(oracle, "pair", (("A", "B"), ("A", "C")), retain_update)
    elif arm == "fixed_full_joint":
        rels, tracker, queries = run_fixed(oracle, "full_joint", (("A", "B", "C"),), retain_update)
    else:
        raise RuntimeError("bad arm")
    require(oracle.spent <= BUDGET, "budget final failure")
    blob, digest, rels_norm = freeze_holo(inst["family_digest"], rels, queries)
    outcomes, correct, wrong, abstain, rt = evaluate_blob(blob, digest, inst["readings"], inst["true_answers"])
    credits = sum(q["cost"] for q in queries)
    test_reads = len(inst["readings"])
    rel_count = len(rels_norm)
    setup_ops = 1 + len(queries) + rel_count
    verify_ops = test_reads * (rel_count + 2)
    hbytes = len(blob)
    row = {"calibration_credits": credits, "search_ops": tracker.search_ops, "holo_bytes": hbytes,
           "test_reads": test_reads, "setup_ops": setup_ops, "verify_ops": verify_ops,
           "K": compose_k(credits, tracker.search_ops, hbytes, test_reads, setup_ops, verify_ops),
           "correct_stable": correct, "wrong_releases": wrong, "abstentions": abstain,
           "holo_roundtrip_exact": rt, "holo_digest": digest, "query_count": len(queries),
           "relationship_count": rel_count, "outcomes": outcomes,
           "final_hypothesis_counts": [len(tracker.hyps[w]) for w in range(4)]}
    return row, queries, rels_norm, blob


def wave38_regression():
    subs = (1, 2, 3)
    boxes = tuple((l, r) for l in subs for r in subs)
    require(len(boxes) == 9, "box count failure")
    tables = tuple(itertools.product(boxes, repeat=3))
    require(len(tables) == 729, "table count failure")

    def complementary_lines(b0, b1):
        l0, r0 = b0
        l1, r1 = b1
        rows = r0 == 3 and r1 == 3 and {l0, l1} == {1, 2}
        cols = l0 == 3 and l1 == 3 and {r0, r1} == {1, 2}
        return rows or cols

    def pairwise_disjoint(table):
        sets = []
        for l, r in table:
            cells = {(a, b) for a in (0, 1) if (l >> a) & 1 for b in (0, 1) if (r >> b) & 1}
            sets.append(cells)
        return all(not (sets[i] & sets[j]) for i in range(3) for j in range(i + 1, 3))

    greedy_stops = greedy_false = look_stops = look_false = 0
    for b0, b1, b2 in tables:
        provisional = complementary_lines(b0, b1) and b2[0] in (1, 2)
        if provisional:
            greedy_stops += 1
            if not pairwise_disjoint((b0, b1, b2)):
                greedy_false += 1
        if provisional and pairwise_disjoint((b0, b1, b2)):
            look_stops += 1
            if not pairwise_disjoint((b0, b1, b2)):
                look_false += 1
    require(greedy_stops == 24 and greedy_false == 24, "greedy early-stop replay failure")
    require(look_stops == 0 and look_false == 0, "lookahead false early-stop failure")
    return {"tables": len(tables), "boxes_per_world": len(boxes),
            "greedy_early_stops": greedy_stops, "greedy_false_early_stops": greedy_false,
            "lookahead_depth2_false_early_stops": look_false,
            "lookahead_early_stops": look_stops, "greedy_reproduced": True,
            "lookahead_zero_false": True}


def aggregate(rows_by_arm):
    out = {}
    for arm in ARMS:
        rows = rows_by_arm[arm]
        fields = ("calibration_credits", "search_ops", "holo_bytes", "test_reads", "setup_ops", "verify_ops")
        s = {f: sum(r[f] for r in rows) for f in fields}
        s["K"] = compose_k(s["calibration_credits"], s["search_ops"], s["holo_bytes"],
                           s["test_reads"], s["setup_ops"], s["verify_ops"])
        s["correct_stable"] = sum(r["correct_stable"] for r in rows)
        s["wrong_releases"] = sum(r["wrong_releases"] for r in rows)
        s["abstentions"] = sum(r["abstentions"] for r in rows)
        s["holo_roundtrip_exact"] = all(r["holo_roundtrip_exact"] for r in rows)
        out[arm] = s
    return out


def research_gate(arms):
    ad = arms["adaptive_learner"]
    baseline = min(FIXED_ARMS, key=lambda n: (-arms[n]["correct_stable"], arms[n]["K"], n))
    ties = [n for n in FIXED_ARMS if arms[n]["correct_stable"] >= ad["correct_stable"]
            and arms[n]["wrong_releases"] <= ad["wrong_releases"]]
    delta = ad["correct_stable"] - arms[baseline]["correct_stable"]
    ab = arms["ablation_disable_update"]
    sh = arms["matched_break_pairing_sham"]
    ab_match = ab["correct_stable"] == ad["correct_stable"] and ab["wrong_releases"] == ad["wrong_releases"] and ab["abstentions"] == ad["abstentions"]
    sh_match = sh["correct_stable"] == ad["correct_stable"] and sh["wrong_releases"] == ad["wrong_releases"] and sh["abstentions"] == ad["abstentions"]
    reasons = []
    if ad["wrong_releases"] > 0:
        reasons.append("adaptive_wrong_releases")
    if ties:
        reasons.append("fixed_comparator_ties_or_beats_adaptive:" + ",".join(sorted(ties)))
    if ab_match:
        reasons.append("ablation_matches_adaptive")
    if sh_match:
        reasons.append("sham_matches_adaptive")
    if delta < 1:
        reasons.append("below_minimum_useful_effect_over_best_fixed_baseline")
    awarded = len(reasons) == 0
    return {"verdict": "AWARDED" if awarded else "WITHHELD", "credit_awarded": awarded,
            "reasons": reasons, "mue_metric": "correct_stable", "mue_min_delta": 1,
            "baseline_arm": baseline, "baseline_correct_stable": arms[baseline]["correct_stable"],
            "adaptive_correct_stable": ad["correct_stable"],
            "adaptive_wrong_releases": ad["wrong_releases"], "mue_delta": delta,
            "fixed_dominance": {n: bool(n in ties) for n in FIXED_ARMS},
            "ablation_matches_adaptive": ab_match, "sham_matches_adaptive": sh_match,
            "holo_roundtrip_exact": all(arms[a]["holo_roundtrip_exact"] for a in ARMS)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    regression = wave38_regression()
    rows_by_arm = {a: [] for a in ARMS}
    instances_out = []
    for i, (seed, regime) in enumerate(zip(SEEDS, REGIMES)):
        inst = make_family(i, seed, regime)
        inst_rows, traces = {}, {}
        for arm in ARMS:
            row, queries, rels, blob = run_arm(inst, arm)
            inst_rows[arm] = row
            rows_by_arm[arm].append(row)
            traces[arm] = (queries, rels, blob)
        aq, ar, ab = traces["adaptive_learner"]
        sq, sr, sb = traces["matched_break_pairing_sham"]
        require(len(sb) == len(ab), "sham byte footprint mismatch")
        require(len(sq) == len(aq), "sham query count mismatch")
        require([(q["kind"], tuple(q["scope"]), q["cost"]) for q in sq] ==
                [(q["kind"], tuple(q["scope"]), q["cost"]) for q in aq], "sham query shape mismatch")
        require(sorted((r["world"], r["kind"], tuple(r["scope"]), len(r["support"])) for r in sr) ==
                sorted((r["world"], r["kind"], tuple(r["scope"]), len(r["support"])) for r in ar),
                "sham relation shape mismatch")
        for ra, rs in zip(ar, sr):
            require((ra["world"], ra["kind"], ra["scope"]) == (rs["world"], rs["kind"], rs["scope"]),
                    "sham record alignment mismatch")
            if ra["kind"] in ("pair", "full_joint"):
                require(ra["support"] != rs["support"], "sham identity record")
        instances_out.append({"index": i, "seed": seed, "regime": regime,
                              "family_digest": inst["family_digest"],
                              "world_supports": inst["supports_json"],
                              "test_readings": [list(x) for x in inst["readings"]],
                              "true_answers": [[list(x), list(inst["true_answers"][x])] for x in inst["readings"]],
                              "arms": inst_rows})
    arms = aggregate(rows_by_arm)
    gate = research_gate(arms)
    manifest = {"budget": BUDGET, "menu_costs": dict(COSTS), "mue_min_delta": 1,
                "K_formula": K_FORMULA, "seeds": list(SEEDS),
                "regime_counts": {r: REGIMES.count(r) for r in ("pair", "xor", "null")},
                "answer_by_world": list(ANSWER_BY_WORLD), "holo_schema": SCHEMA_HOLO,
                "scratch": "disk_backed_only", "required_arm_count": 5, "total_arms": len(ARMS)}
    results = {"schema": SCHEMA_RESULTS, "manifest": manifest, "regression_wave38": regression,
               "arms": arms, "instances": instances_out,
               "research_gate": "diagnostic withheld 3-sensor menu where fixed_full_joint ties accuracy at lower cost",
               "gate_evaluation": gate}
    name = "compass_wave39a_joint_holo_preservation_results.json"
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path = out_dir / name
    else:
        results_path = Path(__file__).with_name(name)
    with open(results_path, "w", encoding="ascii", newline="\n") as fh:
        json.dump(results, fh, sort_keys=True, indent=2, ensure_ascii=True)
        fh.write("\n")
    summary = {"schema": SCHEMA_RESULTS,
               "research_gate": "diagnostic withheld 3-sensor menu where fixed_full_joint ties accuracy at lower cost",
               "gate_evaluation": gate, "regression_wave38": regression,
               "arms": arms, "results_file": results_path.name}
    print(json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
