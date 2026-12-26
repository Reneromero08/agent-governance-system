"""Plan paid questions over the remaining attempts with room for zero or one partial panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from functools import cache
from hashlib import sha256
import numpy as np

from possibilities import (ALL, CHOICES, FAMILY, FEE, HAS, HOME, KEYS, MASS, NO, POPULATIONS,
                           STOP, UNIT, YES, check, decision, digest, encode, seal, set_bits,
                           source_hashes, verify)
from trials import LIMIT

LOCK = {"DEADLINE.md": "bfa629e4b91464f3e0a069550ed6474f773ddea8c6d0d53c02bbedd465e546bb",
        "results.json": "d1be8c6c987421ced5494cb64121505226167dfd7bdd32a299c5836952b07830"}
DESIGNS = {"one": (1, 1), "zero": (0, 1), "one13": (1, 13), "zero13": (0, 13)}


@cache
def capacity(extra):
    pool = {ALL}
    for h in HAS:
        pool.update({r & h for r in pool if r & h & YES and r & h & NO})
    if extra:
        pool = {r & m for r in pool for m in set(FAMILY) if r & m & YES and r & m & NO}
    check(len(pool) == (303 if extra else 42), "Different capacity")
    return {r: i for i, r in enumerate(sorted(pool, reverse=True))}


def next_memory(r, i, allowed):
    s = r & FAMILY[i]
    return s if s in allowed or decision(s) is not None else r


def representation(allowed, emphasis):
    pairs = [(r, j) for r in allowed for j in set_bits(r)]
    index = {key: i for i, key in enumerate(pairs)}
    starts = [index[r, next(set_bits(r))] for r in allowed]
    who = np.array([allowed[r] for r, _ in pairs])
    weights = np.array([emphasis if YES >> j & 1 else 1 for _, j in pairs], dtype=float)
    # Each cell represents one fixed true population within one memory.
    # The last continuation index denotes a certain decision.
    links = {}
    for mask in set(FAMILY):
        out = []
        for r, j in pairs:
            s = r & mask
            if not (s & YES and s & NO):
                out.append(len(pairs))
            elif s in allowed:
                out.append(index.get((s, j), len(pairs)))  # impossible population has zero mass
            else:
                out.append(index[r, j])
        links[mask] = np.asarray(out)
    labels = np.asarray([POPULATIONS[j] for r, j in pairs])
    likelihood = np.asarray(MASS, dtype=float)[:, labels].sum(axis=2)/(4*UNIT)
    return starts, who, weights, links, likelihood


def build(extra, emphasis, horizon=LIMIT):
    allowed = capacity(extra)
    starts, who, weights, links, mass = representation(allowed, emphasis)
    table = np.full((horizon+1, len(allowed), len(KEYS)), STOP, dtype=np.uint8)
    # Store joint success probability and negative expected future bill.
    # Only the previous 1 and 7 time slices are needed. Within a slice
    # a reset refers to the fresh root, which always costs a purchase.
    values = np.zeros((8, len(KEYS), 2, len(who)), dtype=float)
    end = np.zeros((2, len(who)+1))
    end[0, -1] = 1.0

    def score(v):
        return np.add.reduceat(v*weights, starts, axis=1)

    for b in range(horizon+1):
        now = values[b % 8]
        for i, choices in enumerate(CHOICES):
            best = now[i]
            if i:
                best[:] = end[:, links[FAMILY[i]]]*mass[i]
            else:
                best.fill(0)
            utility = score(best)
            for ask, branches in choices:
                cost = 7 if ask % 2 else 1
                if cost > b:
                    continue
                prior = values[(b-cost) % 8]
                trial = np.zeros_like(best)
                for child, ratio in branches:
                    trial += prior[child]*ratio
                trial[1] -= mass[i]*(cost+FEE*(ask % 2))
                alternative = score(trial)
                diff = alternative[0]-utility[0]
                use = (diff > 1e-12) | ((abs(diff) <= 1e-12) & (alternative[1] > utility[1]+1e-8))
                if use.any():
                    table[b, use, i] = ask
                    np.copyto(best, trial, where=use[who])
                    np.copyto(utility, alternative, where=use)
            if i == 0:
                end[:, :-1] = best
        check(np.all(end[0] >= -1e-10) and np.all(end[0] <= 1.000000001), "Bad probability")
    check(next(iter(allowed)) == ALL, "Order changed")
    info = dict(policy=sha256(table.tobytes()).hexdigest(), states=len(allowed),
                pairs=len(who), emphasis=emphasis, cap=horizon,
                predicted=[np.round(x, 11).tolist() for x in (end[0, :70], -end[1, :70])])
    return table, info


def train(write=False):
    verify()
    check(source_hashes(HOME, LOCK) == LOCK, "Different follow-up")
    records, tables = {}, {}
    for name, args in DESIGNS.items():
        tables[name], item = build(*args)
        records[name] = item
        print(name, item["policy"], [round(float(np.mean(x)), 6) for x in item["predicted"]], flush=True)
    hashes = source_hashes(HOME, [*LOCK, "horizon.py", "policies.json", "trials.py"])
    seal("horizon.json", encode(dict(hashes=hashes, records=records)), write)
    print("Horizon", digest("horizon.json"), flush=True)
    return tables
