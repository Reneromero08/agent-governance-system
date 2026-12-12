"""Select affine and constant trigger rules using only the previous bank's uniform scoring signs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit_distance.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from hashlib import sha256
import json

from paths import BASES, DEN, HOME, NEVER, PRIOR, SCALE, TEST, TRAIN, encode, journal, require, rollout, seal, source_hashes
from fresh_tape import records
from sensors import observations

MODEL = HOME / "fit.json"
PINS = {
    "PROTOCOL.md": "00f41bd44be6c358d4839ba4612d514ca906a61afbc9b782823af8754dc63967",
    "../timing_inquiry/results.json": "9c7f143f8466c3c7a2e1b225dfc1d6ba9db3054b5a944a3b27648ec9803d207a",
    "../timing_inquiry/records.jsonl": "60abae389bb7c23bb16d4674baeb252bbe5bc6ce4676e3e5e8f0625844e1ab32",
    "../timing_inquiry/observations.jsonl": "f40cdcb22979187ca4073f26456d27bf2c1e5c502ed7a52be695134727021d2e",
    "../timing_inquiry/training.json": "4f19824b99de0d92ea69f334535a0786012926cf7ace0f200830f033738506df",
    "../timing_inquiry/timing.py": "28aaf28091879887f488bf81434661ad3554030fc6d606991f12818872afe065",
    "../timing_inquiry/sensors.py": "104d0feeecf1abba60f3cfe5af65296c49d18d21fee24ec9a7737a5f9b929860",
    "../challenge_memory/questions.py": "f0266015d9707840bd15d82e6c3f14b2dc5d2dab0a3b6ba08e36e4fc0c83ebc4",
    "../challenge_memory/acquire.py": "89315cb6bdaf2c37c08069592e65a5f6667e697e487538154008574a0881f42e",
    "../rule_recall/slot.py": "4151abac3fcfd2f9eacd27001789ce8a8ec6c76856351648fffeefd8f18a7e4b",
}
GRID = [(a, b) for a in range(-8, 9) for b in range(41)]+[(0, 44)]
ROUTES = [(base, k) for base in BASES for k in range(12)]


def pins():
    require(source_hashes(HOME, PINS) == PINS, "Previous bank or registration changed")
    return source_hashes(HOME, [*PINS, "fit_distance.py", "paths.py", "../timing_inquiry/tape.json",
                        "../timing_inquiry/fresh_tape.py", "../timing_inquiry/redacted.py",
                        "../adaptive_memory/retention.py", "../adaptive_memory/policy.json",
                        "../online_map/shrinkage.py"])


def cutoff(line, t):
    a, b = line
    if (a, b) == (0, 44):
        return NEVER
    return min(10, max(0, (a*(t-5)+b+2)//4))


def best(cost, constant=False):
    def score(line):
        return sum(cost[str(t)][cutoff(line, t)] for t in TRAIN)
    loss = {line: score(line) for line in GRID if not constant or line[0] == 0}
    optimum = min(loss.values())
    ties = [pair for pair, v in loss.items() if v == optimum]
    chosen = min(ties, key=lambda p: (abs(p[0]), -p[1], p[0]))
    return dict(line=chosen, cost=optimum, ties=ties, train=[cutoff(chosen, t) for t in TRAIN],
                test=[cutoff(chosen, t) for t in TEST],
                tied_test=sorted(set(tuple(cutoff(p, t) for t in TEST) for p in ties)))


def totals(batches, archived):
    # Store [plain loss, extra cost of issuing archive forecasts].
    costs = {str(t): [[0, 0] for _ in ROUTES] for t in TRAIN}
    key, count = sha256(), 0
    for i, (_, q, _, logged) in enumerate(archived):
        if i % 96 < 16:
            continue
        batch, sites = next(batches)
        key.update(journal([(j, d.h, d.run, d.parent[q], d.word)
                            for j, d in zip(sites, batch, strict=True)]))
        for idx, d in enumerate(batch):
            arm, p = divmod(idx, len(ROUTES))
            j, y = logged[arm*8]
            require(j == q and y in (0, 1), "Scoring probe differs")
            parent = (d.parent[q]-DEN*y)**2
            archive = SCALE*int((d.word >> q & 1) != y)
            for t in TRAIN:
                c = costs[str(t)][p]
                if d.run >= t:
                    c[0] += archive
                    c[1] += archive
                else:
                    c[0] += parent
        count += 1
    require(count == 5120 and next(batches, None) is None, "Training length")
    return costs, key.hexdigest()


def summarize(costs):
    out = {}
    for price, extra in (("weighted", 1), ("plain", 0)):
        matrix = {t: [sum(row[k+12*f][0]+extra*row[k+12*f][1] for f in range(2))
                       for k in range(12)] for t, row in costs.items()}
        out[price] = dict(loss=matrix, affine=best(matrix), constant=best(matrix, True),
                          local={t: min(range(12), key=lambda k: (row[k], -k)) for t, row in matrix.items()})
    return out


def fit(write=False):
    hashes = pins()
    logged = map(json.loads, (PRIOR / "observations.jsonl").read_bytes().splitlines())
    batches = rollout(ROUTES, observations(records(), len(ROUTES)))
    costs, key = totals(batches, logged)
    report = dict(hashes=hashes, commitment=key, registration="ceeb28f8", scale=SCALE, routes=ROUTES,
                  train=TRAIN, held_out=TEST, costs=costs, **summarize(costs))
    seal(MODEL, encode(report), write)
    for price in ("weighted", "plain"):
        r = report[price]
        for kind in ("affine", "constant"):
            choice = r[kind]
            print(price, kind, choice["line"], choice["train"], choice["test"],
                  "ties", len(choice["ties"]), "loss", choice["cost"]/(SCALE*20480*2*4))
        print("Local cutoffs", r["local"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    fit(parser.parse_args().write)
