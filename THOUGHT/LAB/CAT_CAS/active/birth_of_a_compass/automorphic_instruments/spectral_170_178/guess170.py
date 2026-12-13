"""Infer a missing prime weight before receiving any longer prefixes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse

from band170 import COUNT, HERE, SEEDS, WAVES, digest, load, pins, record, require, sources
from observe170 import TEN, estimate, origin, ten_prefixes
from ambiguity import decide
from strict_match import signature_ok

GUESSES = HERE/"guesses.json"
INF = 10**15
LIMIT = 30_000_000


def waves():
    packet = load(WAVES)
    require(packet["sources"] == sources() and packet["inputs_sha256"] == digest(SEEDS)
            and len(packet["forms"]) == COUNT, "Invalid wave packet")
    return [r["first_three"] for r in packet["forms"]]


def pair(wave, prime):
    require(len(wave) == len(prime) and all(len(x) <= 3 for x in wave+prime),
            "Only triples are eligible")
    pairs, matrix = decide(wave, prime)
    edges = [[i, j, d] for i, row in enumerate(matrix)
             for j, d in enumerate(row) if d is not None and d <= LIMIT]
    distance = [min(INF if v is None else v for v in col)
                for col in zip(*matrix, strict=True)]
    return dict(pairs=[list(p) for p in pairs], eligible=edges, nearest=distance)


def predict(wave, readings, prefixes):
    require(all(len(p) == 10 for p in prefixes), "Unexpected coefficient")
    pairing = pair(wave, [r["eight"] for r in readings])
    pos = {j: i for i, j in pairing["pairs"]}
    estimates = []
    for j, row in enumerate(readings):
        if j in pos:
            times = wave[pos[j]]
            require(signature_ok(times, 3), "Missing ordinal")
            estimates.append(estimate(j, prefixes[j], row["fitted_r"], times))
        else:
            estimates.append(None)
    return dict(pairing=pairing, estimates=estimates)


def guesses():
    frozen = pins("guess170.py", "ten.json", "waves.json", "seeds.json",
                  "../spectral_150_160/ambiguity.py")
    data = load(TEN)
    require(data["sources"] == origin(), "Changed arithmetic fit")
    short = [x["10"] for x in data["rows"]]
    result = predict(waves(), short, ten_prefixes())
    return dict(sources=frozen, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = guesses()
    record(GUESSES, out, args.write)
    print("Ten-prime reciprocal matches", len(out["pairing"]["pairs"]))
