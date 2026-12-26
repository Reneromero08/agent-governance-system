"""Fit retention from paid training observations alone and seal all candidate losses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from itertools import product

from retention import (HERE, DEN, EMPTY, digest, encode, histories, seal, sources, update, weight)

PAID = HERE / "train_paid.jsonl"
MODEL = HERE / "policy.json"
SEARCH = HERE / "search.json"


def steps(raw):
    batch = []
    for i, c, face, (site, bit) in histories(raw, 4):
        if i == c == 0:
            batch = [[] for _ in range(4)]
        batch[c].append(face.evidence(site, bit))
        if i == 79 and c == 3:
            yield from batch


def score(table, episodes):
    total = 0
    for episode in episodes:
        state = EMPTY
        for residual, delta, variance, gain, label in episode:
            total += (residual+weight(state)*delta)**2
            state = update(state, table[label], gain, variance)
    return total


def fit(write=False):
    start = digest(PAID)
    episodes = list(steps(PAID.read_bytes()))
    n = sum(map(len, episodes))
    if n != 10240:
        raise ValueError("Wrong training count")
    print("Training on", n, "paid labels", flush=True)
    grid = list(product(range(0, 17, 4), repeat=4))
    fixed = [(k,)*4 for k in range(17)]
    values = {t: score(t, episodes) for t in sorted(set(grid+fixed))}
    def best(tables):
        return min(tables, key=lambda t: (values[t], t))
    selected, constant = best(grid), best(fixed)
    seal(SEARCH, encode([[t, loss] for t, loss in values.items()]), write)
    data = dict(table=selected, constant=constant[0], unit=16, labels=n, unique=len(values),
                loss=values[selected], fixed_loss=values[constant], scale=n*DEN**2,
                paid=start, search=digest(SEARCH), code=digest(HERE / "fit.py"), **sources())
    if digest(PAID) != start:
        raise ValueError("Changed training input")
    seal(MODEL, encode(data), write)
    print("Selected", selected, "constant", constant[0], "in sixteenths.",
          "Training Brier", data["loss"]/data["scale"], data["fixed_loss"]/data["scale"],
          "SHA-256", digest(MODEL), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    fit(parser.parse_args().write)
