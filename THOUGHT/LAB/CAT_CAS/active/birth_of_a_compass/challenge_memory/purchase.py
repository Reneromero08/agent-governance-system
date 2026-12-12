"""Release one tape answer for each frozen query, then require a blind replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B purchase.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse

from acquire import records, require, schedule, worlds
from questions import PAID, POLICIES, blind, commit, journal, seal
from CAT_CAS._lib.compass_beliefs import visible, vote
from CAT_CAS._lib.compass_replay import buyer


def panel(row, spec, paid):
    votes = row["zero"]
    x = visible([256-n if row["public"] >> j & 1 else n for j, n in enumerate(votes[:48])])
    require(x == row["public"], "Public sign drift")
    q = row["q"]
    buyers = [buyer(votes, w) for w in worlds(row, spec) for _ in POLICIES]

    def pay(sites):
        bits = [vote(buy(j)) for buy, j in zip(buyers, sites, strict=True)]
        require(None not in bits, "Ambiguous paid observation")
        paid.append([x, q, list(zip(sites, bits, strict=True))])
        return bits

    return x, q, pay


def release(paid):
    for row in records():
        if row["i"] == 0:
            spec = schedule(row["s"])
        yield panel(row, spec, paid)


def purchase(write=False):
    paid = []
    key, actions, _ = commit(release(paid))
    require(len(paid) == 64*96, "Incomplete observations")
    seal(PAID, journal(paid), write)
    print("Online forecast commitment", key, flush=True)
    return blind(write, expected=(key, actions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    purchase(parser.parse_args().write)
