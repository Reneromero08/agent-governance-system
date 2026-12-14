"""Reconstruct the development edit and replay blind decisions against byte pins.

FRAME: calibration
CONSTRUCTION INPUTS: sealed parent, learned trits and chosen search costs
VERIFICATION INPUTS: whole-bag replay, locked arithmetic and independent answers
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from pathlib import Path
from hashlib import sha256
import sys

HERE = Path(__file__).resolve().parent
TRAINING = "853452f8e9313349494bacb8d55877445bf54645c69b114314bfef3ba058f39a"
TRANSFER = "cbce9da6083e3d21e2568a2e79d60a789629006bfbd499e5f8cf20fc10a9e94b"


def main():
    mode, = sys.argv[1:]
    if mode not in ("check","development","transfer"):
        raise ValueError("expected check, development or transfer")
    if mode=="check":
        for filename,pin in (("reader42.holo",TRAINING),("transfer42.holo",TRANSFER)):
            if sha256((HERE/filename).read_bytes()).hexdigest()!=pin:
                raise ValueError(filename)
    from evaluate42 import parent, freeze, evaluate, require
    data = parent()
    if mode=="development":
        freeze("record",data)
        return
    if mode=="check":
        require(freeze("check",data)==TRAINING,"changed development")
    pin = evaluate("check" if mode=="check" else "record",TRAINING,data)
    if mode=="check":
        require(pin==TRANSFER,"changed transfer")
        print("Reader 42 exact replay passed",flush=True)


if __name__=="__main__":
    main()
