"""Repeat the exact switch fit with one different scalar observation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B switch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
import sys

from labio import HERE, check, digest, keep, pin, verified, verify_parent
from editor import student
from fit import public_only
from frames import independent
from ledger import ident
from trigger import count, decide, draw, encode, load

COUNT_FIT = "a240ed24e4c6a8257c33eb9d4ea289b5ea0a141a3a799a5259a2b2d5e5098713"
COUNT_RULE = "71b806f96464b351f5b9d38c8a46c00f1dfa1a3a493eee052c5849e8a541d0c0"
FILES = ("rank_trigger.py", "INDEPENDENCE.md", "trigger.py", "trigger.holo", "trigger.json",
         "fit.py", "editor.py", "labio.py", "../student.holo", "../SHA256SUMS")


def run(write):
    verify_parent()
    before = pin(*FILES)
    original = verified("trigger.json", COUNT_FIT)
    surveys = public_only()
    check(ident(surveys) == original["surveys"], "Different surveys")
    reader = student((HERE/"student.holo").read_bytes())
    observations = []
    for i, (obs, row) in enumerate(zip(surveys, original["practice"], strict=True)):
        first = draw(reader, obs, 6400411+i)
        check(count(obs, first) == row["count"], "Different first batch")
        observations.append(dict(row, count=len(independent(obs, first))))
    rule, result = decide(observations)
    packet = encode(rule)
    check(rule == load(packet, digest(packet)) and before == pin(*FILES), "Changed rank rule")
    key = keep("independence.holo", packet, write)
    result.update(practice=observations, additional_shots=0,
                  hashes={**before, "independence.holo": key})
    print("Independent", key, keep("independence.json", result, write))
    print("Optima", result["optimum"], "choice", result["candidates"][result["winner"]])


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
