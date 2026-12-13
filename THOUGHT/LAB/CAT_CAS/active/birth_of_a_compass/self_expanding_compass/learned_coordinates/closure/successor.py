"""Run a cold second-generation reader from one packet and public surveys.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
import sys
from origin import check, decode, ident, pack, restrict_reads, validate
if __name__ == "__main__":
    restrict_reads({"learn.py", "reflect.py", "evolve.py", "panels.py", "judgment.py", "compare.py",
                    "transfer.py", "experiment.py", "evaluate.py", "cohorts.py"})

from compose import active
from succession import reopen


def infer(payload):
    check(set(payload) == {"packet", "pin", "surveys"}, "Unrequested channel")
    pattern, program = reopen(payload["packet"].encode("ascii"), payload["pin"])
    views = payload["surveys"]
    check(type(views) is list and views, "Supply at least one survey")
    return dict(views=ident(views), pattern=pattern, program=program,
                answers=[active(validate(v), pattern, program) for v in views])


if __name__ == "__main__":
    check(sys.argv[1:] == ["worker"], "Use ask.py")
    sys.stdout.buffer.write(pack(infer(decode(sys.stdin.buffer.read()))))
