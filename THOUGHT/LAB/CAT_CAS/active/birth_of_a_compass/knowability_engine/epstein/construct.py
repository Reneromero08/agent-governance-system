"""Propose all rivals in a bounded reduced-form grammar and one question.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: 32 anonymous odd coefficients per independent request.
VERIFICATION INPUTS: none. No oracle import or access to test forms.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from EIGEN_HOLO.holo.container.compass_primon_v5 import compass_score_probe_q16

UNIT = 65536
TOP = 256
QUESTIONS = range(2, 65, 2)


def series(b, c):
    # Q >= (x^2 + y^2)/2. Count the whole box, including both signs.
    r = math.isqrt(2 * TOP)
    out = [0] * (TOP + 1)
    for x in range(-r, r + 1):
        for y in range(-r, r + 1):
            n = x*x + b*x*y + c*y*y
            if 0 < n <= TOP:
                out[n] += 1
    if any(i % out[1] for i in out):
        raise ArithmeticError("nonintegral normalized coefficient")
    return [i // out[1] for i in out]


def expected_score(replies):
    # Each proposed reading is scored BEFORE observing it, once per
    # possible outcome. Weight by multiplicity under a uniform prior.
    m = len(replies)
    if not 1 <= m <= 8:
        raise ValueError("refuse silent truncation by Q16 action capacity")
    actions = [[UNIT * int(j == i) for i in range(m)] for j in range(m)]
    total = 0
    for r in sorted(set(replies)):
        supported = [UNIT * int(x == r) for x in replies]
        out = compass_score_probe_q16([1]*m, [UNIT]*m, actions,
                                      [0]*m, supported, [0]*m)
        total += out["score_q16"] * replies.count(r)
    return total // m


def propose(odds, models):
    if len(odds) != 32 or any(type(v) is not int or v < 0 for v in odds):
        raise ValueError("anonymous odd transcript expected")
    family = [(b, c, row) for b, c, row in models if row[1:64:2] == odds]
    if not family or len(family) > 8:
        return dict(state="out_of_scope", count=len(family))
    scores = []
    for n in QUESTIONS:
        answers = [row[n] for _, _, row in family]
        scores.append(expected_score(answers))
    choice = 2 * (1 + scores.index(max(scores))) if max(scores) else None
    return dict(state="unresolved" if len(family) > 1 else "singleton_in_grammar",
                family=family, scores_q16=scores, ask=choice)


if __name__ == "__main__":
    models = [(b, c, series(b, c)) for b in range(2) for c in range(1, 33)]
    for packet in json.load(sys.stdin):
        forward = propose(packet, models)
        reverse = propose(packet, models[::-1])
        if forward.get("family") and (forward["family"] != reverse["family"][::-1]
                or forward["scores_q16"] != reverse["scores_q16"]):
            raise RuntimeError("enumeration order changed the decision")
        # Ablate the second surviving hypothesis, retaining every other model.
        if len(forward.get("family", [])) == 2:
            pruned = [r for r in models if r != forward["family"][1]]
            closed = propose(packet, pruned)
            if closed["state"] != "singleton_in_grammar" or closed["ask"] is not None:
                raise RuntimeError("omitted-rival control failed")
        print(json.dumps(forward, sort_keys=True, separators=(",", ":")))
