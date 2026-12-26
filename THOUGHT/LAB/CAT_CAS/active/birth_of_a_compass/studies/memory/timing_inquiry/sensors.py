"""Release one decoded observation to each reader on the common four-world tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B train_timing.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from timing import HOME
from acquire import require, schedule, worlds
from CAT_CAS._lib.compass_beliefs import visible, vote
from CAT_CAS._lib.compass_replay import buyer


def release(row, spec, width, coin, log):
    counts = row["zero"]
    x = visible([256-t if row["public"] >> j & 1 else t for j, t in enumerate(counts[:48])])
    require(x == row["public"], "Decoding error")
    readers = [buyer(counts, face) for face in worlds(row, spec) for _ in range(width)]

    def buy(sites):
        bits = [vote(read(j)) for read, j in zip(readers, sites, strict=True)]
        require(None not in bits, "Ambiguous response")
        if log is not None:
            log.append([x, row["q"], coin, list(zip(sites, bits, strict=True))])
        return bits

    return x, row["q"], coin, buy


def observations(rows, width, draw=None, log=None):
    for row in rows:
        if row["i"] == 0:
            spec = schedule(row["s"])
        coin = draw(row["s"], row["i"]) if draw else False
        yield release(row, spec, width, coin, log)
