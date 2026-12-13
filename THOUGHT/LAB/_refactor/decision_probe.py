"""Independent Compass selection experiment. Run in a fresh Python process from Lab."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

HOME = Path(__file__).resolve().parents[1] / "CAT_CAS/active/birth_of_a_compass"
PINS = {
    "noisy_calibration": "ce088a9c771ccfef1e15834472ab780b8a7d5544ae55e664346ee2af472d573c",
    "phase_confidence": "3e4b93198b0ab3d2a2a52a16a5f34a3623a7d2d5d75c20a5317b057321f04b46",
}
SEEDS = (804291, 805291, 806291)
ARMS = ("first", "geometry", "action")
RECEIPT = Path(__file__).with_name("decision_probe.json")


def frozen():
    for lane, expected in PINS.items():
        base = HOME / lane
        manifest = (base / "SHA256SUMS").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != expected:
            raise ValueError("Changed experiment manifest " + lane)
        for line in manifest.decode().splitlines():
            sha, name = line.split("  ")
            path = base / name
            if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("Changed experiment input " + name)
    saved = sys.path[:]
    try:
        sys.path.insert(0, str(HOME / "phase_confidence"))
        import sensor
        import wagers
        for mod in (sensor, wagers):
            if Path(mod.__file__).resolve().parent != HOME / "phase_confidence":
                raise ValueError("Unexpected module")
        return sensor, wagers
    finally:
        sys.path[:] = saved


def score(live, buyers, tests):
    """Collisions of predicted neighbor sets for opposite actions, then for all pairs."""
    yes, no = live & buyers, live & ~buyers
    different = total = 0
    for mask in tests:
        b, w = (yes & mask).bit_count(), (no & mask).bit_count()
        different += b*w
        total += (b+w)**2
    return different, total


def choose(arm, pair, live, buyers, groups):
    if arm == "first":
        return pair[0]

    def cost(u):
        cross, total = score(live, buyers, groups[u])
        return (cross, total) if arm == "action" else (total,)

    return min(pair, key=cost)


def oracle(charts, votes, observe, arm):
    """Pay one idealized question for a complete neighborhood. No access to the map."""
    ids = np.arange(len(votes))
    available = list(range(12))
    trace = []
    while True:
        buy = votes[ids]
        if buy.all() or not buy.any():
            return len(trace), len(ids), bool(buy[0])

        def cost(u):
            patterns = charts[u, ids]
            counts = np.bincount(patterns, minlength=330)
            b = np.bincount(patterns[buy], minlength=330)
            total = int(counts @ counts)
            return (int(b @ (counts-b)), total) if arm == "action" else (total,)

        u = available[0] if arm == "fixed" else min(available, key=cost)
        available.remove(u)
        answer = observe(u)
        ids = ids[charts[u, ids] == answer]
        if not len(ids):
            raise ValueError("Impossible exact neighborhood")
        trace.append(u)


def schedule(seed, i, limit):
    rng = random.Random(seed + i)
    origin = rng.randrange(11)
    tape = [(rng.sample(range(12), 2), rng.randrange(11), rng.randrange(67))
            for _ in range(limit)]
    return origin, tape


def run_arm(sensor, wagers, public, arm, prompts, answer, groups):
    """Choose before the tag, predict before the reply and stop on first release."""
    reader = wagers.Reader(public)
    digest = hashlib.sha256()
    for t, (pair, z) in enumerate(prompts):
        if "move" in reader.record or "empty" in reader.record:
            break
        u = choose(arm, pair, sensor.packed(reader.alive), reader.buy, groups)
        reader.predict(u, z)
        v = answer(t, u)
        reader.see(v)
        digest.update(bytes((u, z, v)))
    return reader.record.get("move"), reader.step, digest.digest()


def summarize(rows):
    out = {}
    for j, arm in enumerate(ARMS):
        run = [r[j] for r in rows]
        out[arm] = dict(correct=sum(a[1] == 1 for a in run), wrong=sum(a[1] == -1 for a in run),
                        deferred=sum(a[1] == 0 for a in run), paid=sum(a[0] for a in run),
                        early_correct=sum(a[1] == 1 and a[2] > 1 for a in run))
    deltas = [r[1][0]-r[2][0] for r in rows]
    both = [r for r in rows if r[1][1] == r[2][1] == 1]
    out["action_vs_geometry"] = dict(fewer=sum(d > 0 for d in deltas), same=deltas.count(0),
                                     more=sum(d < 0 for d in deltas), saved=sum(deltas),
                                     both_correct=len(both),
                                     saved_both=sum(r[1][0]-r[2][0] for r in both))
    return out


def replay(seed):
    sensor, wagers = frozen()
    table, corners = sensor.universe()
    charts = wagers.neighborhoods()[1]
    groups = sensor.fm.agreements()
    rows, ideal = [], {}
    if seed == SEEDS[0]:
        ideal = {key: [] for key in ("fixed", "geometry", "action")}
    trace = hashlib.sha256()
    for i, row in enumerate(sensor.packets()):
        public = sensor.public(row)
        votes = ((np.array(public["menus"])[corners] >> table[:, public["offer"]]) & 1).astype(bool)
        if votes.all() or not votes.any():
            continue
        truth = row["truth"]
        correct = bool((row["menus"][row["corner"]] >> row["edge"]) & 1)
        if votes[truth] != correct or sensor.packed(votes) != sensor.votes(row["menus"], row["offer"]):
            raise ValueError("Different policy binding")
        for arm, data in ideal.items():
            n, left, decision = oracle(charts, votes, lambda u: charts[u, truth], arm)
            if decision != correct:
                raise ValueError("Ideal reader error")
            data.append((n, left))
        origin, tape = schedule(seed, i, sensor.LIMIT)
        prompts = [(pair, (z-tape[0][1]) % 11) for pair, z, _ in tape]

        def answer(t, u):
            _, z, ticket = tape[t]
            return sensor.draw(table[truth], u, ticket, (z-origin) % 11 < 4)

        results = []
        for arm in ARMS:
            move, paid, history = run_arm(sensor, wagers, public, arm, prompts, answer, groups)
            trace.update(history)
            if move is None:
                results.append([paid, 0, 0])
            else:
                t, choice, left = move
                if t != paid or left == 0:
                    raise ValueError("Invalid stopping point")
                results.append([int(t), 1 if choice == correct else -1, int(left)])
        rows.append(results)
        if len(rows) % 20 == 0:
            print("Paired cases", len(rows), file=sys.stderr, flush=True)
    if len(rows) != 173:
        raise ValueError("Different split population")
    return rows, trace.hexdigest(), ideal


def report():
    all_rows, runs = [], []
    for seed in SEEDS:
        rows, digest, ideal = replay(seed)
        if not all_rows:
            oracle_stats = {a: dict(paid=sum(n for n, _ in r), early=sum(k > 1 for _, k in r),
                                    counts={str(n): c for n, c in Counter(x for x, _ in r).items()})
                            for a, r in ideal.items()}
        all_rows.extend(rows)
        runs.append(dict(seed=seed, noisy=summarize(rows), transcript_sha256=digest,
                         outcomes_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest()))
    return dict(inputs=PINS, cases=173, oracle=oracle_stats, runs=runs, aggregate=summarize(all_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = report()
    if args.check and json.loads(RECEIPT.read_text()) != result:
        raise SystemExit("Decision probe receipt differs")
    print(json.dumps(result, indent=2, sort_keys=True))
