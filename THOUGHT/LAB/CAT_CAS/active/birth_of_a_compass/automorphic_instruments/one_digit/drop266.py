"""Rebuild every one-site counterexample from its raw waves and gains.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh drop266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
from grade254 import load,check
from double261 import E,SCALE,ball,bounds,cache
from direct266 import Frame,measure,independent,distance,RADIUS,TARGET
from peel227 import save,mode,need,digest,lock,encoded
import numpy as np

SRC = tuple("""
OMIT266.md drop266.py omit266.py omit266.json pick266.json double261.json
direct266.py direct265.py grade261.py grade260.py coherent262.py worlds261.py
sites262.py double261.py grade254.py peel227.py
""".split())


def reading(g):
    return int((SCALE*(1+abs(g).log())+arb(1)/2).floor().unique_fmpz())


def exercise(f,bank,ids,shift,d,h):
    logs,peaks = {},[]
    for j in ids:
        g,ph = bank[j]
        middle = g+sum(t*ph[p] for p,t in shift.items())
        delta = sum(t*ph[p] for p,t in d.items())
        logs[j] = reading(middle)
        need(-2**62<=logs[j]<2**62,"Out of range")
        for k in (1,-1):
            err = abs(1+abs(middle+k*delta).log()+k*h-arb(logs[j])/SCALE)
            peaks.append(bounds(err,10**24)[1])
    roots = []
    for k in (1,-1):
        v = {p:shift.get(p,0)+k*t for p,t in d.items()}
        # The logs were checked above, including their gains.
        roots.append(independent(f,v,0,[],[])[0])
    half = distance(*[measure(v) for v in roots])//2
    low,high = half-2*RADIUS,half+2*RADIUS+2
    valid = F(max(peaks),10**24)<E
    return dict(ticks=digest(encoded(list(logs.values()))),peak=max(peaks),valid=valid,
                lower=low,upper=high,roots=roots,forces=valid and low>TARGET),logs


def run():
    p = load("omit266.json")
    check(p["inputs"])
    n = p["scale"]
    f = Frame()
    ids = p["ids"]
    need(n==10**12 and ids==load("pick266.json")["ids"]==sorted(set(ids))
         and len(ids)==92 and [c["omit"] for c in p["cases"]]==ids,"Dictionary")
    raw = cache().read_bytes()
    need(digest(raw)==load("double261.json")["packet"]["sha256"],"Baseline")
    tape = np.frombuffer(raw,"<i8")
    bank = {j:f.sensor(j) for j in ids}
    need(all(reading(g)==int(tape[j]) for j,(g,_) in bank.items()),"Different common input")
    rows = []
    for c in p["cases"]:
        j = c["omit"]
        take = [k for k in ids if j!=k]
        flat,move = c["half"],c["mean"]
        need(all(type(v)==int for v in flat+move+[c["gain"]])
             and all(abs(v)+abs(m)<=n for v,m in zip(flat,move,strict=True)),"Box")
        def vec(q):
            return {p:ball(E*F(v,n)) for p,v in zip(f.ps,q,strict=True)}
        h = ball(E*F(c["gain"],n))
        d,m = vec(flat),vec(move)
        base,logs = exercise(f,bank,take,{},d,h)
        need(all(v==int(tape[i]) for i,v in logs.items()),"Different transcript")
        alt,_ = exercise(f,bank,take,m,d,h)
        rows.append(dict(omit=j,base=base,shifted=alt))
    def report(key):
        return dict(forced=sum(r[key]["forces"] for r in rows),
                    invalid=sum(not r[key]["valid"] for r in rows),
                    minimum=min(r[key]["lower"] for r in rows),
                    peak=max(r[key]["peak"] for r in rows),
                    unresolved=[r["omit"] for r in rows if not r[key]["forces"]])
    left = [r["omit"] for r in rows if not (r["base"]["forces"] or r["shifted"]["forces"])]
    summary = dict(base=report("base"),shifted=report("shifted"),fixed=92-len(left),
                   unresolved=left,log_checks=4*92*91,worlds=4*92)
    need(cache().read_bytes()==raw,"Restore")
    print("Single omissions",summary,flush=True)
    return dict(summary=summary,rows=rows,peak_unit=10**24)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("drop266.json",encoded(dict(inputs=src,**run())),write)
