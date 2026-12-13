"""Exact counterfactual coverage of every rule on every legal pair of cues.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from collections import Counter

from bridge import HOME, check, decode, digest, hashes, ident, mode, preserve
from census_joint import matches, rotate
from cycle import basket, record
from receipt import restore
from formalgen import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock
from blind_joint import competition

PIN = "686bdeb49ded4b93446d8c9fd36fd278648de59c06605bc38ab9964ff7811942"
HISTORY = "1028aa651e822e436876f70dcf51330458b0f86fa0821a893fd957b169e5113f"
RULES = range(384)
PAIRS = [(x, x ^ (1 << j)) for x in range(64) for j in range(6)]
BUDGETS = (4, 8, 12, 16, 20)


def certify():
    source = (HOME/"Capacity.lean").read_text()
    lock, key = extract_locked_skeleton(source)
    check(digest(source.encode()) == PIN and verify_repair_preserves_lock(lock, source)[0] and
          lock.count("PROOF_SLOT:") == 2, "Changed capacity proof")
    r = certify_lean_source(source, original_locked_source=lock)
    reports = [f"'Capacity.{s}' depends on axioms: [propext, Quot.sound]"
               for s in ("envelope", "twenty")]
    check(r.passed and r.status == "lean_kernel_verified" and r.lock_sha256 == key and
          r.certificate_sha256 == PIN and r.compiler_output.splitlines() == reports,
          "Missing proof "+r.compiler_output[:300])
    return dict(status=r.status, lock=key, source=PIN, axioms=reports)


def addresses(pair):
    # Treat each possible rule as one edge between a left and right
    # probe. A hit leaves a star. Any opposite probe then tests one edge.
    rows = [matches(cue, q) for cue in pair for q in range(64)]
    coords = [(rotate(pair[0], h//64) ^ (h%64),
               64+(rotate(pair[1], h//64) ^ (h%64))) for h in RULES]
    check(len(set(coords)) == 384 and all(len(v) == 6 for v in rows) and
          all(h in rows[i] and h in rows[j] for h, (i, j) in enumerate(coords)),
          "Collision or missing edge")
    return rows, coords


def coverage(graph, masses):
    rows, ends = graph
    votes = [sum(masses[h] for h in v) for v in rows]
    active = {h for h in RULES if masses[h]}
    cost = {}
    for t in range(1, 20):
        a = votes.index(max(votes))
        check(votes[a] > 0, "No remaining branch")
        stars = [h for h in rows[a] if h in active]
        # After a first hit, the normal vote is just the weight of
        # the individual surviving rule. Break ties by probe address.
        stars.sort(key=lambda h: (-masses[h], ends[h][int(a < 64)]))
        for k, h in enumerate(stars, 1):
            if t+k <= 20:
                cost[h] = t+k
            active.remove(h)
            for addr in ends[h]:
                votes[addr] -= masses[h]
    check(len(cost) <= 99, "Exceeded two-hit upper bound")
    return cost


def distribution(rd):
    favored = (2, 4, 1)[rd-1]
    group = [b for b in range(64) if (b.bit_count() == 1, b % 7 == 2, b.bit_length() == 4)[rd-1]]
    size = len(group)
    nums = [(19 if h//64 == favored else 1)*(size+448*int(h%64 in group)) for h in RULES]
    check(sum(nums) == 24*512*size, "Wrong population weights")
    return nums


def tally(counts, weights, unseen):
    def rate(ids, mass):
        return [sum(counts[h]*mass[h] for h in ids), len(PAIRS)*sum(mass[h] for h in ids)]
    return dict(flat=rate(RULES, [1]*384), matched=rate(RULES, weights),
                new_flat=rate(unseen, [1]*384), new_matched=rate(unseen, weights))


def run(write):
    files = hashes("frontier.py", "Capacity.lean", "carryover.json", "census_joint.py")
    check(files["carryover.json"] == HISTORY, "Wrong prior analysis")
    training, blind = record("train"), record("discover")
    proof = certify()
    known, trials = set(), []
    graphs = {pair: addresses(pair) for pair in PAIRS}
    for rd in range(1, 4):
        row = training[str(rd)]
        state, ranks = restore((HOME/f"generation{rd}.holo").read_bytes(), row["pin"])
        known.update(r["rule"] for batch in row["work"].values() for r in batch
                     if r["rule"] is not None)
        unseen = sorted(set(RULES)-known)
        arms = competition(state, ranks)
        arms.pop("random")
        # These two supplementary arms are told a rule cannot repeat.
        # Keep them separate from the full-world comparison.
        for name in ("original", "edited"):
            arms[name+"_exclude"] = [0 if h in known else w for h, w in enumerate(arms[name])]
        locked = (HOME/f"found{rd}.holo").read_bytes()
        check(digest(locked) == blind[str(rd)]["pin"], "Changed predictions")
        answers = decode(locked)["geometry"]["coordinates"]["answers"]
        population = distribution(rd)
        result = {}
        for label, weights in arms.items():
            curves = {str(b): Counter() for b in BUDGETS}
            costs = {}
            for pair, graph in graphs.items():
                table = coverage(graph, weights)
                if label == "original":
                    check(len(table) == 99, "Uniform optimum missed")
                costs[pair] = table
                for b in BUDGETS:
                    curves[str(b)].update(h for h, cost in table.items() if cost <= b)
            if label in answers:
                for case, log in zip(basket("discover", rd)["fresh"], answers[label]["fresh"], strict=True):
                    h = 64*case["axis"]+case["shift"]
                    steps = costs[tuple(case["cues"][:2])].get(h)
                    check((steps is None and log["rule"] is None) or
                          (steps == len(log["path"]) and log["rule"] == h), "Wrong exact reconstruction")
            result[label] = {k: tally(v, population, unseen) for k, v in curves.items()}
        trials.append(dict(known=len(known), remaining=len(unseen), arms=result))
        for key in ("original", "prior", "edited", "empirical", "original_exclude", "edited_exclude"):
            print(rd, key, {k: round(a/b, 4) for k, (a, b) in result[key]["20"].items()}, flush=True)
    result = dict(hashes=files, proof=proof, pairs=len(PAIRS), rules=384, rounds=trials)
    print(preserve("frontier.json", result, write))


if __name__ == "__main__":
    run(mode())
