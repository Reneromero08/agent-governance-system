"""Grade frozen zero252 predictions. All error distances are integer 1e-12 ticks.

FRAME: calibration
OFF-FRAME: retrospective check on two known small gaps
CARRIER: software_orbit
REPRO: bash ../../automorphic_instruments/compass_cpu.sh grade_zero252.py
"""
from fractions import Fraction as F
from hashlib import sha256
import json
from math import floor
from pathlib import Path

from zero252 import (DATA, HERE, LEVELS, SHIFT, TARGETS, U, encoded, freeze, project,
                     stencil, study)

LIMIT = 30_000_000_000
PIN = "67664e203000512558461a470628898a8abd4e47ae31f594c8a95ab834b4c14d"


def distances(pair, box):
    if pair is None:
        return {"verdict": "abstain"}
    far = max(max(x - lo, hi - x) for x, (lo, hi) in zip(pair, box, strict=True))
    near = max(max(0, lo - x, x - hi) for x, (lo, hi) in zip(pair, box, strict=True))
    return {"far": far, "near": near,
            "verdict": "pass" if far <= LIMIT else "miss" if near > LIMIT else "open"}


def span(pair1, pair2):
    if pair1 is None or pair2 is None:
        return None
    return abs((pair1[0] - pair1[1]) - (pair2[0] - pair2[1]))


def family_bound(S, R, s, q, r, cap):
    """Uniform bound with slack for other candidate stencils."""
    if not (abs(S) <= 4 and abs(R) >= F("3.2") and cap <= F(".30")
            and abs(s) <= F(".00001") and abs(q) >= F(".0062") and abs(r) <= F(".010")):
        return None
    lower = F("3.2") * (2 * F(".00616") / F(".30") - F(1, U))
    return floor((lower - F(".006")) * U) - 2


def obstruction(p, tape, params, box):
    """Necessary condition independent of the nominal Q, G and G response."""
    S, _, H, _ = project(tape, params)
    a, _, b, _, f, g = params
    s, q, delta_h, _ = project(SHIFT, (a, 0, b, 0, f, g))
    _, sin_a = study.audit252.angle(2, 1)
    _, sin_b = study.audit252.angle(*study.PRIMES_EXT[p])
    R, r = H * sin_a / sin_b, delta_h * sin_a / sin_b
    if not R:
        return None
    # Even one choice of endpoints must pass on the clean tape. Thus the
    # clean root X is bounded above without consulting the proposed Q row.
    (lo, hi), (left, right) = box
    largest = max(abs(lo - right), abs(hi - left))
    tick = F(1, U)
    cap = F(largest + 2 * LIMIT + 1, U) / abs(R) + tick
    # Both outputs at both signs must fit the same boxes. Their reported
    # gaps can differ by at most 4*LIMIT. See ZERO252.md for derivation.
    lower = abs(R) * (2 * abs(q - S*s) / cap - tick) - 2 * abs(r) * cap - 2 * tick
    return dict(family_floor_ticks=family_bound(S, R, s, q, r, cap),
                gap_cap_ticks=-floor(-cap * U),
                abs_q_response_ticks=floor(abs(q) * U),
                span_lower_ticks=floor(lower * U),
                excludes=floor(lower * U) > 4 * LIMIT)


def grade():
    arms, tapes, frozen = freeze()
    receipt = (HERE / "zero252_frozen.json").read_bytes()
    if sha256(receipt).hexdigest() != PIN or encoded(frozen) != receipt:
        raise ValueError("Frozen design or forecasts changed")
    grades = json.loads(study.audit252.lock("grades252.json"))["rows"]
    refined = study.audit252.refined57()
    original = json.loads(study.audit252.lock("sealed252.json"))["rows"]
    results = {}
    for name, rows in arms.items():
        results[name] = {}
        for i in LEVELS:
            for p in TARGETS:
                key = f"{i}/{p}"
                pred = frozen["forecast_ticks"][name][key]
                old = grades[i][str(p)]["reference"]
                box = refined[p] if i == 57 else old
                if not all(l <= a <= b <= h for (l, h), (a, b) in zip(old, box, strict=True)):
                    raise ValueError("Reference drift")
                if name == "original" and pred["0"] != original[i]["terms"][str(p)]["primary"]["pair"]:
                    raise ValueError("Baseline mismatch")
                params = stencil(rows, p)
                row = {k: distances(pair, box) for k, pair in pred.items()}
                row["span_ticks"] = span(pred["1"], pred["-1"])
                row["necessary_condition"] = obstruction(p, tapes[i], params, box)
                if pred["0"] is not None:
                    cert = study.certify_pair_exact(p, tapes[i], box, *params)
                    if cert["center"] != pred["0"]:
                        raise ValueError("Independent clean decoder disagrees")
                    row["first_certified_bits"] = None if cert["min_bits"] == 99 else cert["min_bits"]
                results[name][key] = row
    pins = {p.name: sha256(p.read_bytes()).hexdigest() for p in
            (DATA / "grades252.json", DATA / "refine252.json", DATA / "sealed252.json", Path(__file__))}
    return {"frozen_sha256": PIN, "inputs": pins, "results": results}


if __name__ == "__main__":
    print(encoded(grade()).decode(), end="")
