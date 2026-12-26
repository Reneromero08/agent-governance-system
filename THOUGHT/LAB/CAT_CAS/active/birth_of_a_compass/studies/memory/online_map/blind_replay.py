"""Reproduce online forecasts from public views and single-site answers only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blind_replay.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from hashlib import sha256
import json
from pathlib import Path
import sys

from shrinkage import Memory, advance, align, choose

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from CAT_CAS._lib import compass_beliefs as shared

OBSERVED = HERE / "observed.jsonl"


def observer():
    # Generator handshake. At test time the driver must receive the forecast
    # before it can supply the next purchased site and decoded bit.
    warm = shared.BASE
    for _ in range(16):
        public, site, bit = yield
        warm = shared.Rules(public).update(warm, site, bit)
    ref = shared.reference(warm)
    w, rate = (shared.initialize(m, warm) for m in ("partial", "rate"))
    short, long = Memory(), Memory()
    while True:
        public = yield
        r = shared.Rules(public)
        local = r.forecast("partial", w, ref)
        other = r.forecast("rate", rate, ref)
        anchor = r.words[ref]
        choice = choose(align(local.prediction, anchor), align(other.prediction, anchor), short, long)
        site, y = yield choice
        flag = int((anchor >> site & 1) == y)
        short, long, _ = advance(choice, short, long, site, flag)
        w = r.update(local.weights, site, y, mode="partial", ref=ref)
        rate = r.update(other.weights, site, y, mode="rate", ref=ref)


def redacted(raw):
    # Fields are strictly limited to 48 public bits and five separate
    # (location, decoded bit) pairs. Each generator receives one pair.
    rows = iter(map(json.loads, raw.splitlines()))
    n = 0
    for _ in range(32):
        players = [observer() for _ in range(5)]
        for player in players:
            next(player)
        for i in range(96):
            public, answers = next(rows)
            if not 0 <= public < 1 << 48 or len(answers) != len(players):
                raise ValueError("Invalid public panel")
            for player, (j, bit) in zip(players, answers, strict=True):
                if i < 16:
                    player.send((public, j, bit))
                    continue
                issued = player.send(public)
                yield [issued.weights["online"], issued.weights["cumulative"], issued.weights["variance"],
                       issued.mean, issued.spread, *issued.predictions["online"]]
                player.send((j, bit))
                n += 1
    if n != 12800 or next(rows, None) is not None:
        raise ValueError("Wrong observation count")


def commitment(issued):
    total = sha256()
    for forecast in issued:
        total.update((json.dumps(forecast, separators=(",", ":"))+"\n").encode("ascii"))
    return total.hexdigest()


if __name__ == "__main__":
    print(commitment(redacted(OBSERVED.read_bytes())))
