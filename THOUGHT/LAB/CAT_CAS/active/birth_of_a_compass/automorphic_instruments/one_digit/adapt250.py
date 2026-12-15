"""Rebuild the edge schedule if the smallest distinguishing class changes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh adapt250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import defaultdict, Counter
from itertools import product

from bound235 import pins, load
from peel227 import encoded, mode, need, save
from reader250 import Compass, color
from swarm249 import reference
from swarm250 import A, BIT, N, FULL, EVEN, EDGES, DIRECTIONS, trial


class Rebuilt:
    # Reuse the frozen question loop, duplicate check and adaptive splitter.
    # Only the constructor changes. Multiple thin classes are allowed.
    run = Compass.run
    protect = Compass.protect
    split = Compass.split

    def __init__(self, rows, width=11):
        self.rows = rows
        self.scope = "edge"
        self.n = (1 << width)-1
        self.full = (1 << self.n)-1
        self.small, self.large = color(width)
        order = sorted(range(8), key=lambda u: sum(f[u] for f in rows.values()))
        by_rank = defaultdict(list)
        for i, f in rows.items():
            ordered = [f[u] for u in order]
            need(set(ordered) == {0, 1} and sorted(ordered) == ordered, "Not a staircase")
            by_rank[ordered.index(1)].append(i)
        need(set(by_rank) == set(range(1, 8)), "Invisible replacement")
        need(min(map(len, by_rank.values())) >= 2, "Unpaired threshold")
        self.options = {}
        self.guards, self.tests, self.finish = [], {}, []
        for a, t in product(A, range(1, 8)):
            pos = order.index(a)
            g = tuple(sorted(by_rank[t]))
            if t not in (pos, pos+1):
                self.protect(a, g, self.small)
                continue
            d = a, g
            self.options[d] = tuple(order[:pos] if t == pos else order[pos+1:])
            need(bool(self.options[d]), "Missing direction")
            if len(g) >= 4:
                self.protect(a, g[:2], self.large)
                self.protect(a, g[2:], self.small)
            else:
                self.protect(a, g, self.small)
                self.finish.append((d, self.large))
        self.directions = sorted(self.options)
        self.finish.sort(key=lambda x: -len(self.options[x[0]]))
        self.guard_cost = sum(m.bit_count() for m in self.tests.values())
        self.clean_cost = self.guard_cost + sum(m.bit_count() for _, m in self.finish)


def run():
    early, late, _ = reference()
    prior = load("transfer250.json")
    need(pins(*prior["inputs"]) == prior["inputs"], "Prior inputs changed")
    # Negative IDs distinguish late instances from early archive row numbers.
    # The late table is supplied retrospectively by profile multiplicity.
    rows = {-(i+1): f for i, f in enumerate(Counter(late).elements())}
    for chosen in ([], prior["identification"]["example"]):
        try:
            Rebuilt({**rows, **{i: early[i] for i in chosen}})
        except ValueError as exc:
            need(str(exc) == ("Unpaired threshold" if chosen else "Invisible replacement"),
                 "Bad refusal")
        else:
            raise ValueError("Accepted an incomplete panel")
    chosen = prior["identification_and_twins"]["example"]
    rows.update({i: early[i] for i in chosen})
    c = Rebuilt(rows)
    need(len(c.tests) == len(rows)*3 and all(m in (EVEN, FULL ^ EVEN) for m in c.tests.values()),
         "Hole in paired coverage")
    need(all((BIT[x] | BIT[y]) & side for x, y in EDGES for side in (EVEN, FULL ^ EVEN)),
         "Non-covering color")
    for a, g, masks in c.guards:
        need(len(g) > 1 and len({rows[i] for i in g}) == 1 and
             all(c.tests[i, a] == masks for i in g), "Bad duplicate match")

    prices = Counter()
    for a, q in DIRECTIONS:
        for gate in (BIT[1], BIT[3], BIT[N], BIT[3] | BIT[5], EVEN, FULL ^ EVEN, FULL):
            law = a, q, gate
            answer, _ = trial(c, law, audit=True)
            need(answer["law"] == law and answer["audit"]["compatible"], "Wrong diagnosis")
            prices[answer["calls"]] += 1
    plain, _ = trial(c, audit=True)
    need(plain["law"] is None and plain["calls"] == c.clean_cost, "Unstable clean")
    count = 0
    # Both ordinary late instances and the selected bridges. Keep row binding.
    for i, a in product(list(dict.fromkeys([*chosen, -1, -610])), A):
        for x, y in ((1, 3), (N-1, N)):
            word = BIT[x] | BIT[y]
            opposite = 0 if rows[i][a] else 7
            out, _ = trial(c, (a, opposite, word), {(i, a): word}, audit=True)
            need(out["status"] == "reject", "Hidden drift")
            count += 1
    return dict(inputs=pins("adapt250.py", "transfer250.json", "swarm250.py",
                            "proof250.py", "reader250.py"), rows=len(rows), early_ids=chosen,
                clean=c.clean_cost, guard=c.guard_cost, stable=sum(prices.values()), prices=prices,
                direct=count, eligible_edges=len(c.tests)*len(EDGES),
                deferred=[dict(button=a, copies=len(g), choices=c.options[a, g])
                          for (a, g), _ in c.finish])


if __name__ == "__main__":
    write = mode()
    result = run()
    save("adapt250.json", encoded(result), write)
    print({k: v for k, v in result.items() if k != "inputs"})
