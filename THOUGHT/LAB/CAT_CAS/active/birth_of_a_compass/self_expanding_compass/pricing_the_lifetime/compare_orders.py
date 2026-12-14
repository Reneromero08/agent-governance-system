"""Check every batched order against scalar predecessors on two disjoint engineering cases.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from lifetime import check,LIMIT
from parallel_orders import Bank
from plans import experiment
from changing_sources import generate


def verify():
    engine = Bank(2,[2,4,0],11)
    designs = [[j,0,"policy"] for j in range(9)]+[[8,0,"online"]]
    readers = [experiment([2,4,0],11,designs) for i in range(2)]
    orders = [next(r) for r in readers]
    streams = [generate("fit","binary","steady",i)["rows"] for i in (50,51)]
    for t,problems in enumerate(zip(*streams,strict=True)):
        real = engine.commit()
        check(real==b"".join(orders),"Different order at "+str(t))
        feedback = bytes(z>>a&1 for i,z in enumerate(problems) for a in orders[i])
        engine.accept(feedback)
        if t<LIMIT-1:
            orders = [r.send(feedback[i*10:i*10+10]) for i,r in enumerate(readers)]
    return LIMIT*20


if __name__=="__main__":
    print("Matched scalar decisions",verify())
