"""Price a conservative option to ignore a vote, calibrated only on null controls.

FRAME: bridge
CONSTRUCTION INPUTS: Reader 41, independent orientation calibration streams and an explicit risk budget
VERIFICATION INPUTS: new schedules, realized hold rates, priced switches and loss of sensitivity
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from random import Random
import sys
from grade40 import sources, ident, seal, flipped, session, cold, require, PEER, digest
from practice40 import paired
from test41 import READER, recover_lag
from lag40 import serve

PEER27 = "compass_reader39_drift_and_pareto.py"
PIN27 = "51ddad8db2c980c858edd4d1f50030058cea98eac688d12e5fe62c5800963171"


def peer27():
    require(digest((PEER/PEER27).read_bytes())==PIN27,"Wave 27C source")
    sys.path.insert(1,str(PEER))
    from compass_reader39_drift_and_pareto import run_q8_regime_compass
    return run_q8_regime_compass


def train(mode,data):
    (_,code),(rule,_,_),policy,_,_ = data
    original,_ = recover_lag(READER,policy)
    peer27()
    books = []
    for i in range(96):
        seed = 4120000+10*i
        rg = Random(seed+1)
        jobs = [flipped(item,rg.getrandbits(1)) for item in session("front",seed,96,7,11)]
        books.append(paired(jobs,code,rule))
    decisions = sum(len(b)-1 for b in books)
    costs = sum(sum(row[2][16:]) for b in books for row in b)
    path = []
    # Re-run each candidate under its own previous decisions. The feedback
    # may depend on which action was taken, so rates need not be monotone.
    for threshold in range(4*original[1]+1):
        params = original[:3]+(threshold,0)
        activated = changes = total = 0
        for b in books:
            bill,count,events = serve(b,policy,params)
            activated += sum(d!=0 for _,_,_,d,_ in events)
            changes += count
            total += bill
        path.append((threshold,activated,changes,total))
        if 10*activated<=decisions:
            break
    require(10*activated<=decisions,"no cutoff")
    print("null calibration",costs,decisions,path[-2:],params,flush=True)
    return seal("guard41.holo",mode,dict(reader=READER,params=params,paid=costs,steps=decisions,
            peer=PIN27,ledger=path,books=ident(books),inputs=sources("guard41.py","guard.md","test41.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    train(sys.argv[1],cold())
