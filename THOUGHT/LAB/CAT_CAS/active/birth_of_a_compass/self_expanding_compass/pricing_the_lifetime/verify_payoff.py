"""Check the extrapolation calculation, negative controls, physical observations and live Lean proof.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from copy import deepcopy
import sys

from lifetime import (HERE,KIND,END,LIMIT,TRAIN,MODEL,check,digest,restore,save,decide)
from market import PRICE,tasks,create
from read_prices import verify_rules,run,verify_case,TEST,PINS
from compare_orders import verify
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

LAW = "0281a6df25a982e10e7b8d08c5d5ffbc158b798083f39f311eda81ffe12028d7"
SCORES = "a5791b5064cfcc730214d309aab8d1fe1f87e5addbb628db186606e94a22ae0c"


def reject(function,*args):
    try:
        function(*args)
    except ValueError:
        return 1
    raise ValueError("Accepted damaged control")


def exact():
    prices = restore("prices.holo",PRICE,KIND)
    law = prices["rules"][0]
    a,b = law["observed"][2],law["observed"][1]
    p,q = law["slopes"][2],law["slopes"][1]
    debt = (b-a)*law["tail"]
    n = (debt+p-q-1)//(p-q)
    check((n-1)*(p-q)<debt<n*(p-q) and decide(law,LIMIT+n-1)==1 and
          decide(law,LIMIT+n)==2 and LIMIT+n==126874,"Wrong break-even boundary")
    bad = deepcopy(law)
    bad["intervals"][-1][0] += 1
    count = reject(decide,bad,LIMIT+n)+reject(decide,law,0)+reject(decide,law,END+1)
    packet = restore("first.holo",PINS[0],TEST)
    row = packet["histories"][0]
    world = create(tasks("first")[0])
    for k,v in (("stamp","0"*64),("price",row["price"]-1),("logs",row["logs"][:-1])):
        count += reject(verify_case,world,{**row,k:v},prices["reader"][0])
    damaged = deepcopy(row)
    damaged["states"][0]["idx"] += 1
    count += reject(verify_case,world,damaged,prices["reader"][0])
    return dict(first=LIMIT+n,debt=debt,slope_difference=p-q,denominator=law["tail"],rejections=count)


def main(mode):
    src = HERE/"Payoff.lean"
    text = src.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(skeleton.count("PROOF_SLOT:")==3 and digest(text.encode())==LAW and
          verify_repair_preserves_lock(skeleton,text)[0],"Altered theorem")
    vote = proof(src,["Payoff.earned","Payoff.keeps","Payoff.prior"])
    check(vote["sha256"]==LAW and vote["status"]=="lean_kernel_verified","Proof rejected")
    record = run("check")
    check(digest((HERE/"scores.json").read_bytes())==SCORES and record["long_gain"]<0,
          "Lost prediction failure")
    files = ("read_prices.py","verify_payoff.py","run.py")
    result = dict(lean=vote,locked=lock,arithmetic=exact(),scalar=verify(),scores=SCORES,
                  training=TRAIN,weights=MODEL,prices=PRICE,cold=PINS,
                  source={f:digest((HERE/f).read_bytes()) for f in files})
    save("verified.json",mode,result)


if __name__=="__main__":
    main(*sys.argv[1:])
