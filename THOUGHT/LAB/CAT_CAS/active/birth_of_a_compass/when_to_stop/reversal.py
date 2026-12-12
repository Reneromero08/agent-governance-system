"""Post hoc identifiability check for systematic response reversal on the chosen offer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reversal.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from dataclasses import replace
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from run import RECORDS, SEEDS
from trials import build, channels, monitor, panel, plan, read_votes, require, split


HERE = Path(__file__).resolve().parent
EXTRA = HERE / "reversal.json"


def invert(z):
    # Keep every even state and reverse all four signs of each odd state.
    return z ^ (15 if z.bit_count() % 2 else 0)


def family():
    maps = set()
    for rows in permutations([m for m in range(16) if m.bit_count() % 2], 4):
        table = tuple(sum((((x & m).bit_count() % 2) << j) for j, m in enumerate(rows))
                      for x in range(16))
        if len(set(table)) == 16:
            maps.add(table)
    for f in maps:
        g = tuple(map(invert, f))
        require(g != f and g in maps and tuple(map(invert, g)) == f, "Invalid partner")
    return len(maps)


def coupled(seed, recorded):
    w = build(seed)
    train, menu, test, useful = split(w)
    other = w.latent.copy()
    other[np.prod(other, axis=1) == -1] *= -1
    # Neither the controller nor its private sensor belongs to the transcript.
    alt = replace(w, latent=other, b=None, tokens=(), goal=None)
    require(np.array_equal(w.latent[train], other[train]) and
            np.array_equal(w.latent[test], -other[test]), "Target orientation")
    base, previews, decision = plan(w, train, menu)
    rival, offered, copy = plan(alt, train, menu)
    require(decision == copy and base.checks == rival.checks and
            np.array_equal(base.counts, rival.counts) and np.array_equal(base.sums, rival.sums)
            and np.array_equal(previews, offered), "Different visible setup")
    handle = decision["request"]
    require(handle == useful, "No informative request")
    pair = menu[handle]
    raw, y = panel(w, pair, handle)
    raw2, direct = panel(alt, pair, handle)
    x = np.resize(pair, len(y))
    require(np.all(np.isin(raw[::2], w.a[pair[0]])) and np.all(np.isin(raw[1::2], w.a[pair[1]]))
            and np.array_equal(raw, raw2), "Different starting bytes")
    # Sign multiplication removes the starting sign, leaving only the
    # independent four-step noise. Reorder these noise vectors by a fixed
    # permutation, which preserves their joint law in the honest partner.
    noise = direct * alt.target(other[x])
    require(np.array_equal(noise, y * w.target(w.latent[x])), "Different innovations")
    honest = alt.target(other[x]) * noise[np.arange(len(x)) ^ 1]
    swapped = channels(y, seed)["inverted"]
    require(np.array_equal(honest, swapped), "Target transcript mismatch")
    spec = monitor(rival.winners(), offered[handle])
    packed = sum(v << i for i, v in enumerate(read_votes(honest, *spec)))
    require(packed == int(recorded["channels"]["inverted"][0], 16), "Journal mismatch")
    return len(y)


def check_reversal(write=False):
    rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
    require([r["seed"] for r in rows] == list(SEEDS), "Seed list changed")
    maps = family()
    data = dict(maps=maps, pairs=maps//2, worlds=len(rows),
                identical_target_vectors=sum(coupled(r["seed"], r) for r in rows),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                records_sha256=sha256(RECORDS.read_bytes()).hexdigest())
    raw = (json.dumps(data, indent=2, sort_keys=True)+"\n").encode("ascii")
    if write:
        EXTRA.write_bytes(raw)
    require(EXTRA.read_bytes() == raw, "Reversal replay changed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(check_reversal(parser.parse_args().write))
