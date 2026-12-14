"""Fit the online extension exclusively on the original development split.

FRAME: bridge
CONSTRUCTION INPUTS: recovered 40, original development bags and generated delays
VERIFICATION INPUTS: new seeds after this extension is frozen
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from itertools import product
import sys
from trust40 import require
from lag40 import infer, serve
from practice40 import books, VALID
from grade40 import MODEL, sources, seal, cold
from slot40 import install


def calibrate(data,mode):
    (_,code),(rule,_,_),policy,_,_ = data
    law = infer(policy)
    records,dev = books(code,rule,VALID,32)
    results = {}
    for length in (2,law["width"]):
        ranked = []
        for tail in product((6,12,24,48),(0,2,8),(0,2,4,8,12),(0,1)):
            config = (length,)+tail
            values = [serve(book,policy,config)[0] for book in records]
            ranked.append((sum(values),config,[sum(values[j::8]) for j in range(8)]))
        ranked.sort()
        print("lag bank",len(ranked),ranked[:3],flush=True)
        results[str(length)] = ranked
    winner = min(r[0] for r in results.values())
    print("selected",winner,law,flush=True)
    pin = seal("calibration40.holo",mode,dict(reader=MODEL,examples=dev,law=law,
               trials=results,program=winner[1],inputs=sources("lag40.py","calibrate40.py","online.md")))
    return install(mode,pin,policy)


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    calibrate(cold(),sys.argv[1])
