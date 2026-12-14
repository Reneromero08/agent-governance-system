"""Replay the 1,093 actual questions, trigger a new observation and seal the result.

FRAME: bridge
CONSTRUCTION INPUTS: legacy query stream and new handle composition, without holdout labels
VERIFICATION INPUTS: removal of the new channel, identical conflicting inputs and byte recovery
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
import sys
from history38 import replay, SCORED, PAID, PREV
from sensor import fit, detect, require, view
from inherit38 import parent, install, load_child, source, seal, ident, digest


def train(mode):
    base, programs = parent()
    examples = replay(programs[-1])
    n = detect(examples)["pairs"][0][1]
    code0, before = fit(examples[:n])
    blocked, denied = fit(examples, allow=False)
    require(code0 is blocked is None and not before["request"] and denied["request"], "trigger")
    code, audit = fit(examples)
    require(code and all(p[2] & 12 for _, _, p in audit["survivors"]), "unused channel")
    row, op, bit = examples[n]
    bad, impossible = fit([(row,op,bit),(row,op,not bit)])
    require(bad is None and not impossible["survivors"], "contradictory labels")
    print("diagnosis",audit["diagnosis"],"program",code,"fit",audit["cost"],
          "ties",len(audit["survivors"]),flush=True)
    inputs = source("history38.py","sensor.py","inherit38.py","discover38.py","protocol.md")
    inherited = {s:digest((PREV/s).read_bytes()) for s in
                 ("installation.py","program.py","relations.py","unseen.py","evaluate_ops.py")}
    report = dict(fit=audit, code=code, before=before, blocked=denied, impossible=impossible,
                  views=ident([(view(x),v) for x,_,v in examples]), inputs=inputs, inherited=inherited,
                  archive=SCORED, original_training=PAID)
    packet = install(base, programs, code)
    packet["trial"] = ident(report)
    pin = seal("reader38.holo",mode,packet)
    require(load_child(pin)==(programs[-1],code), "cold reader mismatch")
    seal("discovery38.holo",mode,dict(reader=pin, trial=report))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    train(sys.argv[1])
