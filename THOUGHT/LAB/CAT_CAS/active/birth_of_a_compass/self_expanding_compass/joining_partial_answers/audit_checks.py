"""Test that independent checks reject false certificates and that the training witness is minimal.

FRAME: readout
OFF-FRAME: independent evaluation of previously sealed minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
import copy
from hashlib import sha256
import json

from forge import ROOT,check
from judge import bounded,expected,translated_rows
from worlds import draws


def audit_witness():
    raw = (ROOT/"operators.holo").read_bytes()
    check(sha256(raw).hexdigest()=="44994cb8e616b117cc1e3f45bde01b68e13d715ca72533f3a2009f53a994b5c2","Weight change")
    study = json.loads(raw)["geometry"]["coordinates"]["data"]["discovery"]
    w = study["witness"]
    n,D,_,A = w["problem"]
    inputs,t = translated_rows(n,D,A,w["reference"])
    mask = study["repair"]["mask"]
    result = bounded(inputs,t,[i for i in range(len(A)) if mask>>i&1])
    check(result==(4,67599),"Development witness not minimal")
    print("Development reference",result)


def audit_refusals():
    raw = (ROOT/"cohort0.holo").read_bytes()
    check(sha256(raw).hexdigest()=="4f9e1146db4404f9c8a075ecee78ac7ed400bb833e29214846d1f85a34193a61","Prediction drift")
    rows = json.loads(raw)["geometry"]["coordinates"]["rows"]
    cases = draws(0)
    j = next(i for i,t in enumerate(cases) if t[0]=="rank")
    row = rows[j]
    expected(0,j,cases[j],row)
    count = 0
    for field in ("mask","visits","peak","moves","target","source"):
        changed = copy.deepcopy(row)
        arm = changed["plans"]["65536"]["arms"]["learned"]
        if field=="moves":
            changed["moves"][0] = 0
        elif field=="target":
            changed["target"] ^= 1
        elif field=="source":
            changed["source"] = ""
        else:
            arm[field] = {"mask":0,"visits":65537,"peak":4097}[field]
        try:
            expected(0,j,cases[j],changed)
        except ValueError:
            count += 1
        else:
            raise ValueError("Unchecked "+field)
    print("Rejected modified claims",count)


if __name__=="__main__":
    audit_witness()
    audit_refusals()
