"""Compare N12 clique search and Compass packing in a fresh, offline Lab process."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import accumulate, combinations, product
import json
from math import comb
from pathlib import Path
import sys
from textwrap import dedent, indent
from unittest.mock import patch

CAT = Path(__file__).resolve().parents[1] / "CAT_CAS"
OBS = CAT / "active/birth_of_a_compass/studies/geometry/observer_capacity"
N12 = CAT / "baselines/b09_catalytic_register_records/n_stages/n12_door_a_nested_fm_catalysis/phase2_regime_a.py"
PINS = {
    N12: "b44557238c5b74a77d40ba1c008444a494120ef7ceab1139777abb0b9bfc6a9a",
    OBS / "capacity.py": "69ad1369fe81b23c799c178aa49c495226518aa0b5a8d2f1be5e6d1416be8d84",
    OBS / "screen.py": "e227e54f45ebd67535a271fe11c3cf68bf18548b60546d2b0e9f67a9c9d77f05",
    OBS / "validation.py": "c5acb1a93bf1af47a8caa8728c2669b7cb6fb49d498e3c63a034711a3ccc40c9",
    OBS / "disclosures.py": "da015b350f2bfab4f8a19a4acf44c52dff76848bc1d1e84f5f1570588ae09964",
}
RECEIPT = Path(__file__).with_suffix(".json")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def load():
    for path, digest in PINS.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Check changed source {path}")
    # The original nested solver is inseparable from an unrelated experiment
    # driver. Run only its reviewed, hash-pinned search over a new adjacency list.
    block = dedent("\n".join(N12.read_text().splitlines()[259:291]))
    env = {}
    exec("def clique(adj):\n    n_p = len(adj)\n" + indent(block, "    ") + "\n    return best", env)
    sys.path.insert(0, str(OBS))
    import capacity
    import screen
    import validation
    for mod in (capacity, screen, validation):
        require(Path(mod.__file__).resolve() == OBS / (mod.__name__ + ".py"), mod.__name__)
    return env["clique"], capacity, screen, validation


def support_row(k, bits):
    # Private letters and a distinct shared letter for each overlapping pair.
    row = [3] + [1 << (i + 2) for i in range(k)]
    for b, (i, j) in enumerate(combinations(range(1, k + 1), 2)):
        if bits >> b & 1:
            row[i] |= 1 << (k + 2 + b)
            row[j] |= 1 << (k + 2 + b)
    return row


def selected(row, clique, screen):
    peers = range(1, len(row))
    a = tuple(sorted(screen.disjoint(row, peers)))
    adj = [sum(1 << (j-1) for j in peers if not row[i] & row[j]) for i in peers]
    b = tuple(sorted(j+1 for j in clique(adj)))
    return a, b


def brute(k, bits):
    # Independent oracle over edge bits. No support construction or search pruning.
    pairs = tuple(combinations(range(1, k + 1), 2))
    for size in range(k, 0, -1):
        winners = [s for s in combinations(range(1, k + 1), size)
                   if not any(bits >> b & 1 and i in s and j in s for b, (i, j) in enumerate(pairs))]
        if winners:
            return winners
    raise ValueError("No peer")


class Identity:
    """Count binary questions only. No tape or hardware experiment here."""
    @staticmethod
    def carry(value):
        return value

    policy = carry


def replay(row, chosen, faults, capacity, screen, validation):
    n = len(row)
    table = [row] + [[3 if p == i else 4 for i in range(n)] for p in range(1, n)]
    # Fix the same observer and the same ascending peer order for every arm.
    with patch.object(screen, "inspect", return_value=(0,) + chosen):
        plan = screen.compile_plan(table, faults, Identity())
    count = sum(plan.stock)
    require(count == validation.lower(n, len(chosen), faults), "Installation mismatch")
    start = list(accumulate(plan.stock, initial=0))
    stage = cache(lambda y: capacity.continue_after(plan.core, y))
    costs = []
    trials = 0
    for target in range(n):
        worst = 0
        for setting in (0, 1):
            for bad in range(-1, count if faults else 0):
                used = [0] * n

                def answer(p, mask):
                    index = start[p] + used[p]
                    used[p] += 1
                    require(used[p] <= plan.stock[p], "Overdraw")
                    cell = (1 << setting) if p == target else table[p][target]
                    require(cell & mask in (0, cell), "Hidden wiring leak")
                    return int(bool(cell & mask)) ^ int(index == bad)

                guess = screen.respond(plan, answer, stage)
                require(guess == 2*target + setting, (row, chosen, faults, target, setting, bad))
                worst = max(worst, sum(used))
                trials += 1
        costs.append(worst)
    return tuple(costs), trials


def graphs(clique, capacity, screen, validation, sizes=range(2, 7)):
    counts = Counter()
    outcomes = {str(f): Counter() for f in (0, 1)}
    witnesses = {}
    for k in sizes:
        for bits in range(1 << comb(k, 2)):
            row = support_row(k, bits)
            a, b = selected(row, clique, screen)
            winners = brute(k, bits)
            require(a in winners and b in winners, (k, bits, a, b))
            counts["graphs"] += 1
            counts["different_selections"] += a != b
            counts["tied_graphs"] += len(winners) > 1
            if k > 5:
                continue
            for f in (0, 1):
                totals = outcomes[str(f)]
                costs = {}
                for chosen in winners:
                    costs[chosen], trials = replay(row, chosen, f, capacity, screen, validation)
                    totals["plans"] += 1
                    totals["trials"] += trials
                totals["graphs"] += 1
                totals["tied_graphs"] += len(winners) > 1
                # Uniform and a declared 4:1 demand on peer 1. No outcome from
                # a trial is exposed to the deployed policy.
                uniform = {sum(v) for v in costs.values()}
                maxima = {max(v) for v in costs.values()}
                totals["different_uniform"] += len(uniform) > 1
                totals["different_worst"] += len(maxima) > 1
                weights = {s: sum(v) + 3*v[1] for s, v in costs.items()}
                totals["different_weighted"] += len(set(weights.values())) > 1
                totals["better_than_compass"] += min(weights.values()) < weights[a]
                totals["better_than_n12"] += min(weights.values()) < weights[b]
                if a != b and weights[a] != weights[b] and k >= 3 and str(f) not in witnesses:
                    witnesses[str(f)] = dict(k=k, bits=bits, compass=a, n12=b, compass_costs=costs[a],
                                             n12_costs=costs[b], price=validation.lower(k+1, len(a), f))
    return dict(search=counts, replies=outcomes, examples=witnesses)


def disclosures(clique, screen, validation):
    # Project the three parts (1,4), (2,5), (3,6) to the informative receiver.
    # Each hidden peer can be in any part with quota left. Duplicate masks can
    # supply only one clique vertex, so contract them on the N12 side.
    parts = ((1, 4), (2, 5), (3, 6))
    sizes = tuple(sum(2**(i-1) for i in part) for part in parts)
    masks = [sum(1 << (1+i) for i in part) for part in parts]
    rows = []
    for state in product(*(range(n+1) for n in sizes)):
        spare = sum(m for m, x, n in zip(masks, state, sizes) if x < n)
        row = [3] + [m if i < x else spare for m, x, n in zip(masks, state, sizes) for i in range(n)]
        reps = list(dict.fromkeys(row[1:]))
        adj = [sum(1 << j for j, other in enumerate(reps) if not mask & other) for mask in reps]
        size = len(clique(adj))
        selected_size = len(screen.disjoint(row, range(1, 64)))
        require(size == selected_size, state)
        rows.append((sum(state), size))
    out = {"states": len(rows)}
    for f in (0, 1):
        price = validation.lower(64, 3, f)
        ok = [n for n, size in rows if validation.lower(64, size, f) == price]
        bad = [n for n, size in rows if validation.lower(64, size, f) != price]
        out[str(f)] = dict(price=price, retained=min(ok), guarantee=max(bad)+1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    clique, capacity, screen, validation = load()
    data = graphs(clique, capacity, screen, validation)
    data["disclosures"] = disclosures(clique, screen, validation)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.check:
        require(text == RECEIPT.read_text(), "Replay differs from receipt")
    print(text, end="")


if __name__ == "__main__":
    main()
