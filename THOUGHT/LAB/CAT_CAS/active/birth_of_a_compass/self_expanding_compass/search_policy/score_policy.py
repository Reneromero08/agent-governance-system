"""Score the locked deployment, auditing each purchase against the complete finite family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from collections import Counter
from random import Random

from lineage import (BASE, DEV, OLD, WIDTH, check, checked, decode, digest, ident, mode, pins, retain)
from origin import development
from closure.exhaustive import enumerate_all
from closure.compare import elimination
from compose import active
from native import Aperture
from search_policy.transfer_policy import ADMISSION, PHASES, PIN, TRAINING, build, policies
from agenda import read

TRIALS = "c392bdc40466a4dba698b8f7c6f5c90d3c35306ed10bf283e7bee49c98863c10"
FILES = ("score_policy.py", "trials.json", "../learned_coordinates/closure/compare.py",
         "../learned_coordinates/closure/exhaustive.py")
GROUPS = {"priced": (0, 1), "flat": (2,), "shift": (3, 4)}


def reference(case):
    rows = case["rows"]
    stable, d, family, count, support, _ = enumerate_all(rows)
    check(case["dim"] == d, "Wrong device")
    words = [[j for j in range(len(rows)) if m >> j & 1]
             for m in family if m.bit_count() <= WIDTH]
    expected = dict(family=family, words=words, status="witness" if words else "absent",
                    census=ident(stable))
    raw = elimination(rows)
    check(all(raw[k] == v for k, v in expected.items()), "Algebra reference failed")
    r = case["receipt"]
    check(r["before"] == r["after"] and r["pulses"] == 4*r["shots"] > 0 and
          r["shots"] == len(rows)*(len(rows)-d+1), "Bad tape receipt")
    return count, support, expected


def audit(case, ref, phase, record, policy):
    count, support, expected = ref
    n, d = len(case["rows"]), case["dim"]
    rng = Random(case["seed"]+6500000)
    tags = [rng.randrange(8) for _ in range(n)]
    limit = 5+case["level"]*sum(range(d))
    tariff = (149, 106, 0, 232, 23)[phase]
    unspent, denied, forecasts, hits = limit, False, 0, 0
    bought, valid, eligible = set(), set(), {(1 << n)-1}
    check(record["trace"] and record["dim"] == d, "Wrong dimension")
    pilot = tariff & 1
    for q, cost, u, k, guess in record["trace"]:
        check(not denied and q in eligible and q not in bought, "Unauthorized action")
        tag = 0
        for j, address in enumerate(tags):
            if not q >> j & 1:
                tag ^= address
        slow = tariff >> tag & 1
        price = 5 if slow else 1
        if bought and policy is not None:
            check(guess == policy[0] >> (8*pilot+tag) & 1, "Changed forecast")
            forecasts += 1
            hits += guess == slow
        else:
            check(guess is None, "Unexpected forecast")
        bought.add(q)
        check(cost == min(price, unspent), "Bad charge")
        denied = unspent < price
        unspent -= cost
        if denied:
            check(u is None and k is None, "Unpaid information")
            continue
        check(u == int(support[q]) and k >= 0 and 1 << k == int(count[q])+1, "Wrong view")
        if k == 1:
            valid.add(u)
        if k > 1:
            eligible.update(u-(1 << j) for j in range(n) if u >> j & 1)
    check(record["balance"] == unspent and record["denied"] == denied, "Bad balance")
    # Certify independence by explicit enumeration, without the actor's pivot test.
    seen = {0}
    for x in record["leaves"]:
        check(x in valid and x not in seen, "Invented or redundant leaf")
        seen |= {x ^ v for v in seen}
    complete = len(seen) == 1 << d
    if complete:
        check(ident(sorted(seen-{0})) == expected["census"] and
              all(record.get(k) == v for k, v in expected.items()), "Invalid release")
    else:
        check(record["status"] == "unknown" and not record["words"] and
              not record["family"] and "census" not in record, "Partial release")
    return dict(complete=int(complete), absent=int(record["status"] == "absent"),
                denials=int(denied), credits=limit-unspent, requests=len(bought),
                forecasts=forecasts, hits=hits, leaves=len(record["leaves"]))


def regression(pattern, code):
    raw = (OLD/"answers.json").read_bytes()
    c = (BASE/"candidate.holo").read_bytes()
    check(digest(raw) == DEV and digest(c) == PIN, "Untrusted regression input")
    prior = decode(raw)
    weights = decode(c)["geometry"]["coordinates"]["proposal"]["weights"]
    recovered = Aperture.reopen(weights).emit()
    results = [active(o["response"], pattern, recovered) for o in development()+prior["fresh"]]
    check(recovered == code and len(results) == 216 and
          prior["restart"]["warm"] == ident(results), "Earlier capability changed")
    return dict(unchanged=len(results), replay=ident(results), recovered=recovered)


def summarize(stats, phases, cases):
    rows = {}
    for label, outcomes in stats.items():
        totals = Counter()
        dims = Counter()
        pairs = []
        for i, case in enumerate(cases):
            delta = 0
            for j in phases:
                k = len(PHASES)*i+j
                entry = outcomes[k]
                totals.update(entry)
                dims[str(case["dim"])] += entry["complete"]
                delta += stats["edited"][k]["complete"] - entry["complete"]
            pairs.append(delta)
        rows[label] = dict(**totals, by_dim=dict(dims), paired_difference=pairs,
                           edited_wins=sum(z > 0 for z in pairs), ties=pairs.count(0),
                           edited_losses=sum(z < 0 for z in pairs))
    return rows


def run(write):
    blind = checked("trials.json", TRIALS)
    admitted = checked("candidate.json", ADMISSION)
    learning = checked("training.json", TRAINING)
    cases = blind["cases"]
    check(blind["policy"] == policies(learning) and admitted["policy"] == blind["policy"]["edited"]
          and list(PHASES) == blind["phases"] and [v["seed"] for v in cases] ==
          list(range(41900000, 41900096)) and len(blind["policy"]) == 12, "Wrong trial plan")
    inherited = admitted["inherited"]
    retained = regression(*inherited)
    check(blind["cold"] == ident(blind["edited"]) == blind["warm"]["edited"], "Cold drift")
    refs = [reference(c) for c in cases]
    devices = [build(c) for c in cases]
    stats = {}
    for name, policy in blind["policy"].items():
        replay, outcome = [], []
        for case, ref, dev in zip(cases, refs, devices, strict=True):
            for phase in range(len(PHASES)):
                r = read(dev.ticket(phase).open(), *inherited, policy)
                outcome.append(audit(case, ref, phase, r, policy))
                replay.append(r)
        check(ident(replay) == blind["warm"][name], "Changed actions "+name)
        stats[name] = outcome
    tables = {k: summarize(stats, js, cases) for k, js in GROUPS.items()}
    priced = tables["priced"]
    pilot = all(priced["edited"]["complete"] > priced[a]["complete"] for a in ("collector", "frozen"))
    result = dict(hashes=pins(*FILES), tables=tables, regression=retained, devices=len(cases),
                  subsets=sum((1 << len(c["rows"]))-1 for c in cases), algebra=len(refs),
                  shots=sum(c["receipt"]["shots"] for c in cases), trials=len(blind["edited"]),
                  audited=sum(len(v) for v in stats.values()), pilot=pilot,
                  dev_seeds=admitted["gains"])
    for name, row in priced.items():
        print(name, *(r[name]["complete"] for r in tables.values()),
              row["credits"], "paired", row["edited_wins"], row["ties"], row["edited_losses"])
    print("Checked", result["audited"], "pilot", pilot, retain("scores.json", result, write))


if __name__ == "__main__":
    run(mode())
