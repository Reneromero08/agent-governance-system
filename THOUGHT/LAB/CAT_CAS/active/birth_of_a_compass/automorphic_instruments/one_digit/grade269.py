"""Contrast tests on the frozen packet, then all archived numerical fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
from fractions import Fraction as F
from flint import arb,acb,ctx
from peel227 import save,need,mode,digest,encoded
from grade254 import load,check
from posterior260 import E,lift,NS,Z
from spatial269 import Q,J,up,down

S=10**18


def contrast(column,ids):
    # Difference the borrowed words in their signed 64-bit carrier. The
    # subtraction itself is modulo 2^64. Check exact lift on this packet.
    a,b=map(ids.index,J)
    def pack(t):
        need(-2**62<=t<2**62,"Input range")
        return t.to_bytes(8,"little",signed=True)
    tape=bytearray(b"".join(map(pack,column)))
    original=bytes(tape)
    def get(i):
        return int.from_bytes(tape[8*i:8*i+8],"little",signed=True)
    def change(sign):
        tape[8*a:8*a+8]=((get(a)+sign*get(b))%2**64).to_bytes(8,"little")
    change(-1)
    diff=get(a)
    need(tape!=original and diff==column[a]-column[b],"Subtract")
    change(1)
    need(tape==original,"Undo")
    return dict(contrast=diff,restored=digest(tape))


def fit_test(p):
    # Anonymous sealed coefficients are opened only in this control.
    frozen=load("posterior260.json")
    truth=load("truth260.json")
    check(frozen["inputs"])
    check(truth["inputs"])
    z=[[acb(0,-arb(87*j)/200)*(arb(m)/5).log() for m in NS] for j in J]
    basis=[[v.exp() for v in row] for row in z]
    out={}
    for f,k in zip(frozen["rows"],truth["rows"],strict=True):
        need(k["input"]==f["input"] and k["id"] not in out,"Fit key")
        v=lift(f["x"])
        a,b=[abs(1+sum(t*y for t,y in zip(row,v,strict=True))/Z) for row in basis]
        out[k["id"]]=(a,b)
    need(sorted(out)==list(range(76)),"All fits")
    correct=0
    contrasts=[]
    for i,rows in enumerate(p):
        a,b=out[i]
        hits=[abs(v*Q-mid)<rad for v,(mid,rad) in zip((a,b),rows,strict=True)]
        correct+=all(hits)
        x=(a/b).log()*Q
        contrasts.append((down(x),up(x)))
    keep=[[j for j,(a,b) in enumerate(contrasts) if a<=hi and lo<=b]
          for lo,hi in map(log_interval,p)]
    return dict(correct=correct,matched=sum(i in s for i,s in enumerate(keep)),
        shifted_rejected=sum((i+1)%76 not in s for i,s in enumerate(keep)),
        wrong_kept=sum(j!=i for i,s in enumerate(keep) for j in s),
        unique=sum(s==[i] for i,s in enumerate(keep)),contrast=contrasts)


def log_interval(p):
    (a,b),(c,d)=p
    need(a>b>0 and c>d>0,"Log of zero")
    return (down((arb(a-b)/(c+d)).log()*Q),up((arb(a+b)/(c-d)).log()*Q))


def families(d,extra):
    return [[(v["center"],v["radius"]+extra) for v in row["estimates"]] for row in d["rows"]]


def test(rows,tapes):
    intervals=list(map(log_interval,rows))
    errors=(2*E*Q).__ceil__()
    need(errors==2 and E==F(95,10**7)/2**27,"Noise budget")
    def single(t):
        tick=t["contrast"]
        x=tick*Q//S
        y=-((-tick*Q)//S)
        gaps=[max(a-y,x-b) for a,b in intervals]
        return dict(reading=[x,y],excluded=sum(g>errors for g in gaps),
                    nearest=gaps.index(min(gaps)),gap=min(gaps),slack=min(gaps)-errors,
                    direction=sum(a>y+errors for a,b in intervals))
    return dict(noise=errors,bounds=intervals,verdicts=[single(t) for t in tapes])


def run():
    ctx.prec,ctx.threads=256,1
    d=load("disks269.json")
    check(d["inputs"])
    check(load("judge267.json")["inputs"])
    ids=load("aim267.json")["ids"]
    cols=load("off267.json")["columns"]
    need(list(J)==d["sites"] and Q==d["scale"] and len(cols)==10 and
         len(set(ids))==len(ids)==92 and all(len(c)==92 for c in cols),"Grid")
    tapes=[contrast(y,ids) for y in cols]
    need(all(tapes[a]["contrast"]==tapes[b]["contrast"] for a,b in [(0,1),(4,5)]),"Gain")
    finite=families(d,d["remaining68"])
    full=families(d,d["remaining68"]+d["remaining_infinite"])
    arms=[test(f,tapes) for f in (finite,full)]
    need(all(c<=a<=b<=e for (a,b),(c,e) in zip(*(z["bounds"] for z in arms),strict=True)),"Nested")
    controls=fit_test(finite)
    return dict(tapes=tapes,finite=arms[0],infinite=arms[1],controls=controls,unit=Q)


if __name__=="__main__":
    x=run()
    print(x["infinite"]["verdicts"])
    print({k:v for k,v in x["controls"].items() if k!="contrast"})
    save("grade269.json",encoded(x),mode())
