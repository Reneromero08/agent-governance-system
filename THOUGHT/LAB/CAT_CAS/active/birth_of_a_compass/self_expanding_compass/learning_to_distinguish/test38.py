"""Apply only the instruction read from the frozen weights.

FRAME: calibration
CONSTRUCTION INPUTS: sealed parent and child, unseen opaque offers
VERIFICATION INPUTS: archived commitments, fresh grades and source integrity
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
from sensor import require
from history38 import PREV
from inherit38 import load_child, reopen, source, ident, digest, seal

MODEL = "2a417f7a851677286feea2dee40880cf13ac126252c728421ece129fd55d2ef1"
LEARN = "17f055739166c272b67967f6c7291a9039250a85ac6c03773d5048bc7f616dc2"


def cold():
    reader, code = load_child(MODEL)
    learn = reopen("discovery38.holo", LEARN)
    trial = learn["trial"]
    child = reopen("reader38.holo", MODEL)
    require(learn["reader"]==MODEL and child["trial"]==ident(trial), "trial")
    require(trial["code"]==list(code) and trial["inputs"]==source(*trial["inputs"]), "program")
    require(all(digest((PREV/s).read_bytes())==v for s,v in trial["inherited"].items()), "ancestry")
    print("cold program",code,flush=True)
    return reader, code


def score(mode):
    from allocation38 import evaluate
    reader, code = cold()
    trial = evaluate(reader, code)
    return seal("panels38.holo",mode,dict(reader=MODEL,trial=trial,
                                         sources=source("test38.py","allocation38.py")))


if __name__=="__main__":
    import sys
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    score(sys.argv[1])
