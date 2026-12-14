"""Train and install the history rule before generating test streams.

FRAME: bridge
CONSTRUCTION INPUTS: recovered solver, practice profiles and validation costs
VERIFICATION INPUTS: previous programs, cold weight read, source hashes and parent restoration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import sys
from trust40 import require, LAST, PEER
from learn40 import fit
from reader40 import (parent,install,restore,seal,sources,ident,digest,NEON,NEON_PIN)

FILES = ("trust40.py","practice40.py","learn40.py","reader40.py","discover40.py","protocol.md")
BASE = ("grade39.py","sessions39.py","operator39.py","order39.py","feedback39.py","reader39.py")


def discover(mode):
    model,history,(reader,code),(rule,static,plan) = parent()
    require(plan[:2]==(17,16) and digest((PEER/NEON).read_bytes())==NEON_PIN,"lineage")
    policy,record = fit(code,rule)
    record.update(inputs=sources(*FILES),inherited={k:digest((LAST/k).read_bytes()) for k in BASE},
                  peer=NEON_PIN)
    child = install(model,history,policy)
    child["trial"] = ident(record)
    pin = seal("reader40.holo",mode,child)
    require(restore(pin)==((reader,code),(rule,static,plan),policy),"recovered rule")
    seal("fit40.holo",mode,dict(reader=pin,trial=record))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    discover(sys.argv[1])
