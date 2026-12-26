"""Private preparations, named costs and purchase-only replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import lcm, prod
from pathlib import Path
from random import Random

import observer
import bench
from bench import pop, require, rig, reuse, audit
import guard
import witness

HERE = Path(__file__).resolve().parent


@dataclass
class Device:
    seed: int
    row: tuple
    live: pop.Device
    laws: tuple
    anchors: tuple
    model: object
    costs: Counter
    zero: bytes
    steps: tuple
    period: int
    origin: int


def setup(index, seed, tape):
    source = json.loads((bench.BLIND.parent/"selective_resolution"/"faults.json").read_bytes())
    rows = [tuple(r) for pair in source["primes"]["twins"] if pair["cap"] == 2 for r in pair["rows"]]
    require(len(rows) == 12, "Unexpected sources")
    row = rows[index]
    board = pop.device(pop.MAIN, Random(seed))
    mixer = Random(seed+1)
    laws = [mixer.sample(range(m), m) for m in board.widths]
    costs = Counter()
    local, saved, cycles = reuse.discover(row, laws, costs)
    live = pop.Device(tuple(board.widths[j] for j in local), bytes(board.flips[j] for j in local))
    data, model = reuse.fit("periodic", row, board, laws, local, saved, cycles, seed, tape, costs, sha256())
    stats, failure = audit.check_model(model, live)
    require(failure is None and stats["valid_adaptive"], "Invalid calibration")
    period = lcm(*live.widths)
    a, b, _ = row
    return Device(seed, row, live, tuple(tuple(laws[j]) for j in local),
                  tuple(site.anchor for site in local.values()), model, costs, data[0],
                  tuple(site.step for site in local.values()), period, -b*pow(a, -1, period) % period)


class Session:
    """Stable, private command permutations on two unknown preparations."""
    def __init__(self, device, reset, task, laws, digest):
        self.device = device
        self.shifts = (reset, task)
        self.laws = laws
        self.cost = Counter()
        self.digest = digest

    def hit(self, i, side, word):
        require(0 <= i < len(self.laws) and side in (0, 1) and len(word) > 0, "Invalid purchase")
        self.cost["pulses"] += len(word)
        self.cost["words"] += 1
        return int(rig.hit(self.device.row, self.shifts[side], self.laws[i], word))

    def run(self, i, policy):
        """Re-run the local algorithm from its purchased binary transcript."""
        trace = []

        def ask(side, word):
            answer = self.hit(i, side, word)
            trace.append((side, word, answer))
            self.digest.update(bytes([i, side, answer])+len(word).to_bytes(2, "big")+bytes(word))
            return answer

        decision = policy(ask)
        history = iter(trace)

        def replay(side, word):
            saved, command, bit = next(history)
            require((saved, command) == (side, word), "Divergent pulse")
            return bit

        require(policy(replay) == decision and next(history, None) is None, "Incomplete replay")
        return decision


def remember(device, digest):
    session = Session(device, 0, 0, device.laws, digest)
    memory = {}
    for group in observer.chains(device.model, device.zero):
        i = group[-1]
        size, step = len(device.laws[i]), device.steps[i]
        memory[i] = session.run(i, lambda ask: observer.coordinate(
            size, step, lambda word: ask(observer.RESET, word)))
    return memory, session.cost


def observe(session, memory):
    device = session.device
    seen = []

    def read(i, length):
        size = len(session.laws[i])
        reset, task = session.run(i, lambda ask: observer.local_chart(size, ask))
        family = observer.local_family(size, length, memory[i], reset, task)
        seen.append((i, length, family))
        return family

    outcome = observer.estimate(device.model, device.zero, read)
    history = iter(seen)

    def replay(i, length):
        j, depth, family = next(history)
        require((j, depth) == (i, length), "Divergent chain purchase")
        return family

    require(observer.estimate(device.model, device.zero, replay) == outcome
            and next(history, None) is None, "Incomplete central replay")
    return outcome


class OldMarket(bench.Market):
    """Only the reset shifts. All old repair logic remains unchanged."""
    def __init__(self, session):
        super().__init__(session.device, session.shifts[1], enumerate(session.laws))
        self.reset = session.shifts[0]

    def fire(self, i, command, kind):
        if kind == guard.TASK:
            return super().fire(i, command, kind)
        hit = rig.hit(self.device.row, self.reset, self.laws[i], (command,))
        self.trace.extend((kind, i, command, hit))
        self.costs["reference" if kind == guard.REFERENCE else "search"] += 1
        self.costs["pulses"] += 1
        return hit


def cases(device):
    uniform, rich, mixer = (Random(device.seed+i) for i in (10, 11, 12))
    dims = pop.levels(device.live.widths)

    def draw(k):
        if k < 16:
            return uniform.randrange(1, device.period+1)
        return prod(p**rich.randrange(depth+1) for p, depth in dims)

    for k in range(32):
        reset, task = draw(k), draw(k)
        laws = tuple(tuple(mixer.sample(range(m), m)) for m in device.live.widths)
        yield "stable_reshuffled", 0, task, laws
        yield "moving_unchanged", reset, task, device.laws
        yield "moving_reshuffled", reset, task, laws


def sources(names):
    return {s: sha256((HERE/s).read_bytes()).hexdigest() for s in names}


def save(data, filename, write):
    bench.write_or_check(data, str(HERE/filename), write)
