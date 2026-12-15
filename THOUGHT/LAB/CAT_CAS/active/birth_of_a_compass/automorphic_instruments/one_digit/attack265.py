"""Propose further challenges on the shortest list before any root grade.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh attack265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from compact265 import setup
from pack265 import candidate
from judge265 import Frame,integer
from attacks264 import adversary
from grade254 import load,check
from peel227 import need,digest,encoded,save,mode,lock

SRC = ("CORE265.md","WHOLE265.md","attack265.py","whole265.json","attacks264.py",
       "compact265.py","judge265.py","pack265.py","grade254.py","peel227.py")


def challenge(ids):
    from attacks264 import model
    T = integer(Frame())
    A,cs,_ = setup()
    trial = adversary(*model(),ids)
    old = trial["candidate"]
    if old:
        old.pop("exception")
    shots,choices = [],[]
    for k,c in cs.items():
        p,r = candidate(A,T,c,set(ids),k)
        shots.append(dict(k=k,**p))
        if r:
            choices.append((len(r),len(shots)-1))
    return dict(ids=ids,old=trial,energy=shots,
                chosen=min(choices)[1] if choices else None)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    a = load("whole265.json")
    check(a["inputs"])
    result = challenge(a["arms"]["active"]["answer"])
    save("attack265.json",encoded(dict(inputs=pins,**result)),write)
