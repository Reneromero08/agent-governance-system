"""Plan sensor recipes in a new process using only recalibration and previously learned programs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
import json
import sys
import subprocess

from spaces import ROOT,check
from ports import propose
from memory import decode,reopen,digest,open_record,package,previous,save

PARENT = "a348fdb837ef67e865cfd9089e0641ee6e9d6c76035c40980eec3490060115b0"
KIND = "compass.constructed_sensors.v1"
FILES = ("meter.py","ports.py","construct.py")


def main(mode):
    native = reopen(PARENT)
    programs = decode(native)
    operation,period = previous.decode(native)
    print("Recovered",programs,operation,period,flush=True)
    raw = subprocess.check_output(["python3","-B",str(ROOT/"meter.py")])
    cases = []
    for i,line in enumerate(raw.splitlines()):
        row = propose(i,json.loads(line),programs,period)
        print(i,row["n"],row["variation_rank"],[r[-1]["status"] for r in row["variants"].values()],
              flush=True)
        cases.append(row)
    check(len(cases)==24,"Missing challenge")
    data = dict(parent=PARENT,programs=programs,period=period,cases=cases,
                sources={f:digest((ROOT/f).read_bytes()) for f in FILES})
    envelope = package(KIND,data,"preserve_accessible_measurement_families")
    check(open_record(envelope,digest(envelope),KIND)==data,"Failed transfer")
    save("sensors.holo",envelope,mode)


if __name__=="__main__":
    main(*sys.argv[1:])
