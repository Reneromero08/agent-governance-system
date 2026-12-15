"""Test all 92 deletions against one actual log tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh path266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
from grade254 import load,check
from double261 import E,SCALE,ball,bounds
from direct266 import Frame,measure,independent,distance,RADIUS,TARGET
from drop266 import reading
from theory194 import proof
from peel227 import save,mode,need,digest,lock,encoded

SRC = tuple("""
SAME266.md same266.py same266.json CompassOmit.lean path266.py
limit266.json drop266.py pick266.json double261.json direct266.py
direct265.py grade261.py grade260.py coherent262.py worlds261.py
sites262.py double261.py grade254.py peel227.py theory194.py
""".split())


def run():
    p = load("same266.json")
    check(p["inputs"])
    data = p["selected"]
    ids,S = p["ids"],p["unit"]
    need(S==10**12 and ids==load("pick266.json")["ids"]==sorted(set(ids))
         and len(ids)==92 and [t["omit"] for t in data["pairs"]]==ids,"Order")
    f = Frame()
    bank = {j:f.sensor(j) for j in ids}
    def vec(w):
        need(all(type(v)==int and abs(v)<=S for v in w),"Wave box")
        return {p:ball(E*F(v,S)) for p,v in zip(f.ps,w,strict=True)}
    def wave(j,v):
        g,ph = bank[j]
        return g+sum(t*ph[p] for p,t in v.items())
    center = vec(data["shift"])
    tape = {j:reading(wave(j,center)) for j in ids}
    need(all(-2**62<=v<2**62 for v in tape.values()),"Wire range")
    def error(j,v,gain):
        delta = abs(1+gain+abs(wave(j,v)).log()-arb(tape[j])/SCALE)
        return bounds(delta,10**24)
    base = max(error(j,center,0)[1] for j in ids)
    need(F(base,10**24)<E,"Unreachable transcript")
    rows = []
    for pair in data["pairs"]:
        j = pair["omit"]
        peaks,skips,roots = [],[],[]
        for side in pair["sides"]:
            v = vec(side[:-1])
            need(type(side[-1])==int,"Gain")
            h = ball(E*F(side[-1],S))
            peaks.append(max(error(i,v,h)[1] for i in ids if i!=j))
            skips.append(error(j,v,h)[0])
            roots.append(independent(f,v,0,[],[])[0])
        need(len(roots)==2,"Two worlds")
        half = distance(*[measure(q) for q in roots])//2
        low,high = half-2*RADIUS,half+2*RADIUS+2
        valid = F(max(peaks),10**24)<E
        forces = valid and low>TARGET
        need(not forces or F(max(skips),10**24)>E,"Incompatible with upper proof")
        rows.append(dict(omit=j,peaks=peaks,skips=skips,lower=low,upper=high,
                         roots=roots,valid=valid,forces=forces))
    summary = dict(forced=sum(r["forces"] for r in rows),
                   invalid=sum(not r["valid"] for r in rows),
                   peak=max(max(r["peaks"]) for r in rows),
                   minimum=min(r["lower"] for r in rows),
                   unresolved=[r["omit"] for r in rows if not r["forces"]],
                   reachable=base,retained=len(ids)*2*(len(ids)-1),
                   withheld=2*len(ids),worlds=2*len(ids))
    print("Same path",summary,flush=True)
    return dict(summary=summary,rows=rows,transcript=list(tape.values()),unit=10**24,
                proof=proof("CompassOmit",("hit","adaptive","fixed")))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("path266.json",encoded(dict(inputs=src,**run())),write)
