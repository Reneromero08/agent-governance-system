"""Retrospective independent reconstruction of every proposed edit rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
LEDGER = "8d3a09c1b12c00e0e2b0b438817ad9f4fa5382e5183b087d10e52c7d2a4ea7cd"
LOCK = "9e5de02f5b74c3ceed933237b28d5791927b5dc598f9747bb604262090ecdb02"
SCORE = "fd1bd4aec5dfd0768cf890d70787c4a20fcc20649f7db40da7b86b2ed4a48805"


def require(ok):
    if not ok:
        raise ValueError("Unreproduced selection comparison")


def read(name, pin):
    raw = (HERE/name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin)
    return json.loads(raw)


def fingerprint(votes):
    return hashlib.sha256(json.dumps(votes, separators=(",", ":")).encode()).hexdigest()


def rebuild(previous, record):
    # Directly score each permissible alternative on the sparse observations.
    # No fitting library, hand rule, validation or evaluation outcomes here.
    observations = record["examples"]
    current = previous.copy()
    columns = [[] for _ in current]
    residual = []
    for j, sample in enumerate(observations):
        value = sample[-1]
        for index, count in sample[:-1]:
            columns[index].append((j, count))
            value -= current[index]*count
        residual.append(value)
    loss = sum(r*r for r in residual)
    initial = loss
    path = [current.copy()]
    changes = []
    for _ in range(32):
        best = loss
        for shift in (1, -1):
            for index, column in enumerate(columns):
                if abs(current[index]+shift) > 1:
                    continue
                trial = loss
                for row, count in column:
                    r = residual[row]
                    trial += (r-shift*count)**2-r*r
                if trial < best:
                    best, ix, step = trial, index, shift
        if best == loss:
            break
        for row, count in columns[ix]:
            residual[row] -= step*count
        current[ix] += step
        loss = best
        changes.append([ix, step, loss])
        path.append(current.copy())
    evidence = record["learning"]
    require(initial == evidence["before"] and changes == evidence["updates"] and
            loss == evidence["after"] == 0)
    return path


def run():
    chain = read("lineage.json", LEDGER)
    body = read("edit3.holo", chain["runs"][2]["pin"])["geometry"]["coordinates"]
    current = [0]*144
    complete, chosen = [], []
    for entry in body["journal"]:
        data = entry["data"]
        path = rebuild(current, data)
        grades = [r["grade"] for r in data["proposals"]]
        require(len(path) == len(grades))
        eligible = [i for i, rank in enumerate(grades) if rank[0] > grades[0][0]]
        choice = max(eligible, key=grades.__getitem__)
        current = path[choice]
        require(choice == data["selected"] and fingerprint(current) == entry["emission"])
        chosen.append(current)
        complete.append(path[-1])
        print("Round", entry["round"], "chosen", grades[choice], "zero error", grades[-1])
    require(complete[0] == chosen[1] == complete[1] and chosen[0] != chosen[1])
    # A movement creates a negative vote only on exact convergence.
    analytic = []
    for gap in range(0, 17, 2):
        for move in range(2, 17, 2):
            analytic.extend([int(gap == 0), -int(gap == move)])
    require(complete[2] == analytic and chosen[2] != analytic)
    sealed = read("blind.json", LOCK)
    scores = read("scores.json", SCORE)
    for rd, name, source in [(2, "current", 0), (3, "direct", 2)]:
        obj = read(f"probes{rd}.holo", sealed["runs"][rd-1]["pin"])["geometry"]["coordinates"]
        key = fingerprint(complete[source])
        require(obj["selectors"][name] == key)
        baseline = "previous" if rd == 2 else "current"
        results = scores["rounds"][rd-1]["arms"]
        print("Round", source+1, "terminal vector", key, "matches", rd, name,
              results[name]["curve"][-1], "vs", baseline, results[baseline]["curve"][-1])


if __name__ == "__main__":
    run()
