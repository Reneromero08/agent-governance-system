"""Ask the admitted reader about a fresh calibration supplied as JSON on standard input.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import json
import sys

from common import HOME, WIDTH, check, decode, ident, worker
from views import bits


def ask(surveys):
    check(isinstance(surveys, list) and surveys, "Expected one or more calibration matrices")
    for s in surveys:
        check(type(s) is dict and set(s) == {"lines", "response"} and type(s["lines"]) is int
              and 4 <= s["lines"] <= 12 and type(s["response"]) is list and
              1 <= len(s["response"]) <= 16 and all(type(v) is int and 0 < v < 1 << s["lines"]
                                                   for v in s["response"]),
              "Use only lines (4 to 12) and response (1 to 16 nonzero binary masks)")
    packet = (HOME/"aperture.holo").read_text("ascii")
    result = worker("cold.py", dict(packet=packet, surveys=surveys))
    check(result["view"] == ident(surveys) and len(result["answers"]) == len(surveys),
          "Mismatched public input")
    return [dict(status=a["status"], complete=a["complete"], rank_queries=a["ranks"],
                 requery_depth=len(a["levels"]), button_limit=WIDTH,
                 minimal_cancellations=[list(bits(k)) for k in a["family"]], legal_programs=a["words"])
            for a in result["answers"]]


if __name__ == "__main__":
    given = decode(sys.stdin.buffer.read())
    single = isinstance(given, dict)
    answers = ask([given] if single else given)
    print(json.dumps(answers[0] if single else answers, indent=2))
