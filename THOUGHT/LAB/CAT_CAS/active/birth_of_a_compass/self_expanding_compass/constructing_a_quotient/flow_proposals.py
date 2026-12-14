"""Seal the full comparison family on disjoint directed inputs without a veto or solver.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
import sys

from inputs import HYPOTHESES,check,fresh,marking,summary,trials
from remember_relation import HERE,decode,digest,ident,old,open_record,package,reopen,save,student

KIND = "compass.observation_transfer.v1"


def main(mode,pin):
    check(mode in ("record","check"),"Bad mode")
    w = reopen(pin)
    program = student.decode(w)
    h = decode(w)[0]
    code = old.decode(w)[-1]
    rows = []
    for i,g in enumerate(fresh()):
        base = marking(g,program,code)
        keys = [summary(g,base,hyp) for hyp in HYPOTHESES]
        outputs = []
        for tag,flags in trials(base,377023+i):
            accepted = [j for j,hyp in enumerate(HYPOTHESES) if summary(g,flags,hyp)==keys[j]]
            outputs.append(dict(tag=tag,accept=accepted,selected=h in accepted))
        rows.append(dict(instance=ident(g),anchor=list(base),outputs=outputs))
    data = dict(weights=pin,selected=h,rows=rows,source=digest((HERE/"flow_proposals.py").read_bytes()))
    raw = package(KIND,data,"predict_substitutability")
    check(open_record(raw,digest(raw),KIND)==data,"Read error")
    save("flow.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
