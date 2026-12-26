"""Plan sign questions with no observation of the hidden member.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import *


def ask(fam):
    table=old()
    qs=[q for q,e in fam["local"]]
    forbidden={q for q,e in fam["local"] if e}
    kernel=fam["kernel"]
    B=Basis()
    chosen=[]
    later=[]
    erased=[]
    for p in primes(N+1,LIMIT):
        if p in forbidden or not split(p):
            continue
        w=projected(mask(p,qs),kernel)
        if not direction(table,p)[1]:
            if w and len(erased)<25:
                erased.append(p)
            continue
        if len(chosen)==len(kernel):
            if w and len(later)<32:
                later.append([p,w])
        elif B.add(w,1<<len(chosen))[0]:
            chosen.append([p,w])
    need(len(chosen)==len(kernel) and len(later)==32,"challenge rank")
    return dict(chosen=chosen,held=later,zero_candidates=erased)


if __name__=="__main__":
    data=ask(load("family"))
    print(len(data["chosen"]),data["chosen"][-1][0],data["held"][-1][0])
    save("questions",data)
