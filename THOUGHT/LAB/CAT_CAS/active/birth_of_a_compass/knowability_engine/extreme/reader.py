"""Determine field support via exact on-demand prime readings.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from compile_bank import HERE, emit
from fractions import Fraction as Q
from hashlib import sha256
import json


def decide(program, ask):
    cache, passed, tried = {}, [], 0
    for d, code, certified in program:
        tried += 1
        for p in code:
            if p not in cache:
                cache[p] = ask(p)
            if not -2 <= cache[p] <= 2:
                raise ValueError("outside instrument range")
            if cache[p] < 2:
                break
        else:
            if certified:
                result = d
                break
            passed.append(d)
    else:
        result = "unknown" if passed else "mixed"
    digest = sha256(str(list(cache.items())).encode()).hexdigest()
    return dict(verdict=result, target_rows=tried, queried=len(cache),
                max_address=max(cache, default=None), tape_sha256=digest)


def program_from(rows):
    order = sorted(rows, key=lambda r:(len(r["code"]),r["d"]))
    return [(r["d"],r["code"],not r["missing"]) for r in order]


if __name__ == "__main__":
    program = program_from(json.loads((HERE/"bank.json").read_text())["rows"])
    raw = json.loads((HERE/"observed.json").read_text())
    out = [decide(program, lambda p: Q(packet.get(str(p),0))) for packet in raw]
    emit("predictions", out)
    print([(r["verdict"],r["queried"]) for r in out])
