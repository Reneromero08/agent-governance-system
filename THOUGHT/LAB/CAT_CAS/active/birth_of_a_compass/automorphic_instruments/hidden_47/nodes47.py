"""Match first triples, then use the sealed pairs to release fourth forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B nodes47.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether modelling a third omitted mode improves the first two estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor

from base47 import ARMS, check, finish, options, pins, require
from fit47 import zeros
from nodes41 import decide

SRC = ("nodes47.py", "fit47.py", "fits.json", "../hidden_41/nodes41.py",
       "../spectral_170_178/guess170.py", "../spectral_150_160/ambiguity.py",
       "../hardening/strict_match.py")


def match(write):
    frozen = pins(*SRC, "waves.json")
    wave = [t["first_three"] for t in check("waves.json")["forms"]]
    rows = check("fits.json")["rows"]
    matches = {arm: decide(wave, [r["triples"][arm] for r in rows]) for arm in ARMS}
    finish("matches.json", frozen, write, matches=matches)


def predict(job):
    p, row = job
    q = {k: zeros(p, row["r"], row["raw"][k], 4) for k in ARMS}
    require(all(q[k][:3] == row["triples"][k] for k in ARMS), "Triple drift")
    return q


def fourth(args):
    frozen = pins(*SRC, "matches.json", "prefixes.json")
    require(set(check("matches.json")["matches"]) == set(ARMS), "Freeze decision first")
    jobs = list(zip(check("prefixes.json")["packets"], check("fits.json")["rows"], strict=True))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(predict, jobs if args.write else reversed(jobs)))
    finish("forecasts.json", frozen, args.write, rows=rows if args.write else rows[::-1])


if __name__ == "__main__":
    args = options(__doc__, ("match", "fourth"))
    if args.stage == "match":
        match(args.write)
    else:
        fourth(args)
