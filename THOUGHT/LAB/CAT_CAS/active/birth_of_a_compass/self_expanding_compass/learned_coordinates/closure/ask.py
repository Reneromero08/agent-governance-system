"""Ask the sealed second reader about one survey or a batch on standard input.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import json
import sys

from origin import HERE, WIDTH, bits, check, decode, digest, ident, validate, worker

PIN = "66274169770493854dab4cc43f08804a990eae0f92cc52750f6d95c333edcbe0"


def cold(surveys):
    check(type(surveys) is list and surveys, "No surveys")
    for s in surveys:
        validate(s)
    packet = (HERE/"successor.holo").read_bytes()
    check(digest(packet) == PIN, "Wrong packet")
    out = worker("successor.py", dict(packet=packet.decode("ascii"), pin=PIN, surveys=surveys))
    check(out["views"] == ident(surveys) and len(out["answers"]) == len(surveys),
          "Worker replied to another request")
    return out


def ask(surveys):
    return [dict(complete=r["complete"], status=r["status"], button_limit=WIDTH,
                 rank_queries=r["ranks"], parent_seeds=r["seeds"], combinations=r["calls"],
                 verified_nonempty=r["count"], minimal_cancellations=[list(bits(w)) for w in r["family"]],
                 legal_programs=r["words"]) for r in cold(surveys)["answers"]]


if __name__ == "__main__":
    obj = decode(sys.stdin.buffer.read())
    single = type(obj) is dict
    result = ask([obj] if single else obj)
    print(json.dumps(result[0] if single else result, indent=2))
