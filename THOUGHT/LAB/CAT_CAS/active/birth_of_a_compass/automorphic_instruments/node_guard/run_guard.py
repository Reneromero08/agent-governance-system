"""Freeze prime triples, match against the separate wave channel, then forecast fourths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_guard.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np

from guardbase import ARMS, HERE, check, finish, options, pins, require
from enclose import Sine, scan, isolate
from fit47 import Locked
from nodes41 import decide

# Several earlier experiments have a module named probe.
spec = spec_from_file_location("probe47", HERE.parent/"hidden_47/probe.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
probe, locate = prior.probe, prior.locate

SOURCES = ("run_guard.py", "enclose.py", "fits.json", "prefixes.json",
           "../hidden_47/probe.py", "../hidden_47/fit47.py", "../hidden_47/base47.py",
           "../hidden_41/nodes41.py", "../spectral_170_178/guess170.py",
           "../spectral_170_178/observe170.py", "../spectral_140_150/adaptive.py",
           "../prime_observer.py", "../spectral_150_160/ambiguity.py",
           "../hardening/strict_match.py", "../apparatus.py")


def observe(prefix, row, n):
    b = row["b"]
    wave = Sine(b)
    coeff = np.asarray(b, float)/2**52
    freq = np.arange(1025)*(15/4096)

    def evaluate(t):
        return np.sin(np.outer(t, freq))@coeff

    roots, proofs = {}, {}
    for method in ("local", "global"):
        result = scan(wave, method == "local")
        refinement = isolate(wave, result, n)
        roots[method] = refinement["roots"]
        proofs[method] = dict(screen=result, refinement=refinement)
    coarse = np.arange(1, 25)/2
    roots["coarse"] = locate(evaluate, coarse, evaluate(coarse), n)
    p = probe(evaluate, n)
    roots["fixed"], roots["probe"] = p["original"], p["roots"]
    instrument = Locked([*prefix, *np.clip(row["raw"], -2., 2.)], row["r"], 538134)
    q = probe(instrument.values, n)
    roots["locked"], roots["locked_probe"] = q["original"], q["roots"]
    require(set(roots) == set(ARMS), "Arms")
    return dict(roots=roots, certificates=proofs, extra=[p["extra"], q["extra"]])


def calculate(write, n):
    files = ("matches.json", "triples.json") if n == 4 else ()
    frozen = pins(*SOURCES, *files)
    rows = check("fits.json")["rows"]
    inputs = check("prefixes.json")["packets"]
    if n == 4:
        require(set(check("matches.json")["matches"]) == set(ARMS), "Freeze matches")
        prior = check("triples.json")["rows"]
    jobs = list(zip(inputs, rows, strict=True))
    with patch("builtins.open", side_effect=ValueError("Unscheduled file read")), \
            patch("io.open", side_effect=ValueError("Unscheduled file read")):
        out = [observe(p, row, n) for p, row in (jobs if write else reversed(jobs))]
    if not write:
        out.reverse()
    if n == 3:
        finish("triples.json", frozen, write, rows=out)
    else:
        for original, x in zip(prior, out, strict=True):
            require(all(v[:3] == original["roots"][name] for name, v in x["roots"].items()),
                    "Triple changed")
            for name, arm in x["certificates"].items():
                before = original["certificates"][name]
                require(arm.pop("screen") == before["screen"] and
                        arm["refinement"]["resolved"][:3] == before["refinement"]["resolved"],
                        "Count or bracket drift")
        finish("forecasts.json", frozen, write, rows=out)


def match(write):
    frozen = pins(*SOURCES, "triples.json", "waves.json")
    wave = [t["first_three"] for t in check("waves.json")["forms"]]
    rows = check("triples.json")["rows"]
    matches = {a: decide(wave, [s["roots"][a] for s in rows]) for a in ARMS}
    finish("matches.json", frozen, write, matches=matches)


if __name__ == "__main__":
    args = options(__doc__, ("triples", "match", "fourth"))
    if args.stage == "match":
        match(args.write)
    else:
        calculate(args.write, 3 if args.stage == "triples" else 4)
