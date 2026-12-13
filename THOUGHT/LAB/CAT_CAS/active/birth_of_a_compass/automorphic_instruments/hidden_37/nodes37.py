"""Freeze reciprocal matches using triples alone before forecasting fourths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B nodes37.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor

from base37 import BANDS, KNOWN, NEW, check, finish, load, old, options, pins, require
from fit37 import ARMS, roots
from guess170 import pair

ORIGIN = ("nodes37.py", "fit37.py", "fits.json", "../spectral_170_178/guess170.py",
          "../spectral_150_160/ambiguity.py", "../hardening/strict_match.py")
WAVE_INPUTS = ("waves.json", *(old(key, "waves") for key in KNOWN))


def waves(key):
    return (check("waves.json") if key == NEW else load(old(key, "waves")))["forms"]


def decide(triples, readings):
    require(all(len(x) <= 3 for x in triples+readings), "Fourth entered match")
    result = pair(triples, readings)
    return {k: result[k] for k in ("pairs", "eligible")}


def match(write):
    frozen = pins(*ORIGIN, *WAVE_INPUTS)
    fits = check("fits.json")["panels"]
    panels = {}
    for key in BANDS:
        wave = [w["first_three"] for w in waves(key)]
        panels[key] = {arm: decide(wave, [r["triples"][arm] for r in fits[key]]) for arm in ARMS}
        print("Pairs", key, {arm: len(v["pairs"]) for arm, v in panels[key].items()})
    finish("matches.json", frozen, write, panels=panels)


def predict(job):
    prefix, fit = job
    values = {arm: roots(prefix, fit, arm, 4) for arm in ARMS}
    require(all(z[:3] == fit["triples"][arm] for arm, z in values.items()), "Prefix changed")
    return values


def fourth(workers, write):
    frozen = pins(*ORIGIN, "matches.json", "prefixes.json")
    require(set(check("matches.json")["panels"]) == set(BANDS), "Seal pairings first")
    inputs = check("prefixes.json")["panels"]
    fits = check("fits.json")["panels"]
    panels = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key in BANDS:
            panels[key] = list(pool.map(predict, zip(inputs[key], fits[key], strict=True)))
            print("Fourth predictions", key, len(panels[key]), flush=True)
    finish("forecasts.json", frozen, write, panels=panels)


if __name__ == "__main__":
    args = options(__doc__, ("match", "fourth"))
    if args.stage == "match":
        match(args.write)
    else:
        fourth(args.workers, args.write)
