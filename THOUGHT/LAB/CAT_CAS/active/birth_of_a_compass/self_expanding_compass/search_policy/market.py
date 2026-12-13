"""Simulate the paid calibration service without exposing rows to the agenda.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from random import Random

from lineage import DEV, OLD, check, decode, digest, ident, span
from agenda import Reader, bank, search
from views import Survey


def tariffs(seed):
    return sum(1 << t for t in Random(seed).sample(range(8), 4))


NORMAL = tariffs(971331)
SHIFT = tariffs(198742)


class Device:
    def __init__(self, rows, seed, level):
        self.rows = rows
        self.survey = Survey(rows, 1 << len(rows))
        rng = Random(seed)
        self.tags = [rng.randrange(8) for _ in rows]
        self.dim = len(rows)-span(rows)
        self.budget = 5+level*(self.dim*(self.dim-1)//2)

    def ticket(self, phase):
        return Meter(self, phase)


class Meter:
    def __init__(self, device, phase):
        self.device = device
        self.budget = device.budget
        self.left = self.budget
        self.tariff = (NORMAL, NORMAL ^ 255, 0, SHIFT, SHIFT ^ 255)[phase]
        self.invoices = []
        self.denied = False
        self.bought = set()

    def request(self, q):
        s = self.device.survey
        check(type(q) is int and 0 <= q <= s.full and q not in self.bought and not self.denied,
              "Invalid purchase")
        self.bought.add(q)
        k = bank(s.full ^ q, self.device.tags)
        price = 1+4*(self.tariff >> k & 1)
        if price > self.left:
            self.denied = True
            result = (self.left, None, None)
        else:
            result = (price, *s.view(q))
        self.left -= result[0]
        self.invoices.append((q, *result))
        return result

    def open(self):
        return Reader(self.device.tags, self.budget, self.request)


def practice():
    payload = (OLD/"answers.json").read_bytes()
    check(digest(payload) == DEV, "Wrong historical packet")
    # Project only the earlier public calibrations. No old scores or action traces.
    views = decode(payload)["fresh"]
    return [Device(v["response"], 729300+i, (2, 3, 5)[i%3]) for i, v in enumerate(views)]


class Bench:
    def __init__(self, episodes, pattern):
        self.episodes = episodes
        self.pattern = pattern
        self.charged = self.queries = self.calls = self.trials = 0

    def score(self, policy, events=None):
        completed = seeds = cost = 0
        for dev, phase in self.episodes:
            m = dev.ticket(phase)
            s = m.open()
            d, xs = search(s, self.pattern, policy)
            check(s.left == m.left and d == dev.dim, "Incorrect receipt")
            completed += len(xs) == d
            seeds += len(xs)
            cost += m.budget-m.left
            self.queries += len(s.trace)
            if events is not None:
                events.append(dict(tags=s.tags, history=s.trace, dim=d, known=len(xs), left=s.left))
        self.charged += cost
        self.calls += 1
        self.trials += len(self.episodes)
        return [completed, seeds, -cost]

    def usage(self):
        return dict(calls=self.calls, trials=self.trials, views=self.queries, credits=self.charged)


def diagnose(bench):
    events = []
    score = bench.score(None, events)
    unfinished = [i for i, e in enumerate(events) if e["known"] < e["dim"]]
    counts = [[0, 0] for _ in range(16)]
    for e in events:
        tags = e["tags"]
        full = (1 << len(tags))-1
        pilot = int(e["history"][0][1] == 5)
        for q, cost, u, _, _ in e["history"]:
            if u is not None:
                counts[8*pilot+bank(full ^ q, tags)][int(cost == 5)] += 1
    return dict(trigger=bool(unfinished), failed=unfinished, parent=score, counts=counts,
                history=ident(events), witness=events[unfinished[0]] if unfinished else None)
