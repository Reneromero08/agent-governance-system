"""Detect an order-sensitive ceiling and teach a new rule from the parent's completed answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from functools import lru_cache
from itertools import permutations
from random import Random
import sys

from origin import (PARENT_PIN, bits, check, decode, ident, pack, restrict_reads, validate)
if __name__ == "__main__":
    restrict_reads({"cohorts.py", "transfer.py", "panels.py", "judgment.py", "successor.py"})

import numpy as np
from admit import reopen
from cold import publish
from compose import address, combine
from discovery.learn import Aperture, POP, STEPS, train
from ledger import residual
from relearn import basis, rotate
from search import explore

SEEDS = range(86300, 86305)


def disguise(surveys, seed):
    rng = Random(seed)
    views, orders = [], []
    for s in surveys:
        mix = basis(s["lines"], rng)
        rows = validate(s)
        order = list(range(len(rows)))
        rng.shuffle(order)
        views.append(dict(lines=s["lines"], response=[rotate(rows[j], mix) for j in order]))
        orders.append(order)
    return views, orders


def restore(masks, order):
    return {sum(1 << order[k] for k in bits(w)) for w in masks}


def inspect(surveys, pattern):
    changed, orders = disguise(surveys, 82117)
    faults, practice, raw, public = [], [], [], []
    for i, (s, alt, order) in enumerate(zip(surveys, changed, orders, strict=True)):
        rows = validate(s)
        a = explore(rows, pattern)
        b = explore(validate(alt), pattern)
        public.append(publish(a))
        left = set(a["family"])
        right = restore(b["family"], order)
        check(all(residual(rows, bits(w)) == 0 and w for w in left | right),
              "Unsound parent")
        raw.append([a, b])
        if a["complete"] and b["complete"]:
            check(left == right, "Completed answers disagree")
            practice.extend((i, x, y) for x, y in permutations(a["family"], 2))
        elif left != right:
            witness = min(left ^ right)
            faults.append(dict(index=i, witness=witness, present=[witness in left, witness in right],
                               ranks=[a["ranks"], b["ranks"]], sizes=[len(left), len(right)],
                               symmetric_difference=len(left ^ right)))
    return dict(raw=ident(raw), published=ident(public), faults=faults), practice


class Practice:
    def __init__(self, surveys, pairs):
        # Precompute disjoint button groups with equal local addresses.
        # Supervision is a direct calibration check. No target word is given.
        self.pairs = Random(86421).sample(pairs, min(512, len(pairs)))
        n = len(self.pairs)
        check(n > 0, "Missing practice")
        self.codes = np.zeros((16, n), np.int64)
        self.effects = np.zeros_like(self.codes)
        self.left = np.zeros(n, np.int64)
        self.right = np.zeros_like(self.left)
        for t, (idx, x, y) in enumerate(self.pairs):
            rows = surveys[idx]["response"]
            self.left[t], self.right[t] = x, y
            for j, row in enumerate(rows):
                k = address(x, y, j, len(rows))
                self.codes[k, t] |= 1 << j
                self.effects[k, t] ^= row

    @lru_cache(maxsize=None)
    def score(self, table):
        take = list(bits(table))
        words = np.bitwise_or.reduce(self.codes[take], axis=0)
        effect = np.bitwise_xor.reduce(self.effects[take], axis=0)
        return int(((words != 0) & (words != self.left) & (words != self.right) &
                    (effect == 0)).sum())

    def audit(self, surveys, table):
        count = 0
        for i, x, y in self.pairs:
            rows = surveys[i]["response"]
            other = combine(table, x, y, len(rows))
            count += other not in (0, x, y) and not residual(rows, bits(other))
        check(count == self.score(table), "Fast reward disagrees with calibration")


def reflect(surveys, pattern):
    observation, pool = inspect(surveys, pattern)
    if not observation["faults"]:
        return dict(observation=observation, trained=0)
    task = Practice(surveys, pool)
    runs, winner = [], None
    for seed in SEEDS:
        best, trajectory = train(task, seed, False)
        shuffled, null = train(task, seed, True)
        neural = Aperture.reopen(best["weights"])
        check(neural.emit() == best["program"], "Checkpoint mismatch")
        task.audit(surveys, best["program"])
        erased = neural.emit(erase=True)
        rng = Random(28301000+seed)
        sample = [rng.randrange(65536) for _ in range(POP*STEPS)]
        uniform = max(sample, key=task.score)
        runs.append(dict(seed=seed, initial=trajectory[0]["score"], best=best["score"],
                         epoch=best["epoch"], program=best["program"], core=ident(best["weights"]),
                         trace=trajectory, shuffled=null, null=shuffled["score"],
                         erased=[erased, task.score(erased)], uniform=[uniform, task.score(uniform)]))
        if winner is None or (best["score"], -best["epoch"]) > (winner["score"], -winner["epoch"]):
            winner = dict(seed=seed, **best)
    simple = [[k, task.score(k*4369)] for k in range(16)]
    return dict(observation=observation, trained=len(runs), practice=task.pairs, available=len(pool),
                runs=runs, selected=winner, context_free=simple, distinct=task.score.cache_info().currsize)


def worker():
    msg = decode(sys.stdin.buffer.read())
    check(set(msg) == {"parent", "surveys"}, "Extra channel")
    pattern = reopen(msg["parent"].encode("ascii"), PARENT_PIN)
    data = msg["surveys"]
    # Select by ordinary completion only, without testing for order effects.
    clean = reflect([v for v in data if explore(validate(v), pattern)["complete"]], pattern)
    check(clean["trained"] == 0, "Unnecessary fit")
    out = reflect(data, pattern)
    sys.stdout.buffer.write(pack(dict(out, pattern=pattern, quiet=clean, inputs=ident(data))))


if __name__ == "__main__":
    check(sys.argv[1:] == ["worker"], "Use run.py")
    worker()
