"""Compute the late prime table by lattice sums, without reading any packet truth.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
from math import isqrt
from random import Random
from ledger22 import HERE, need, pin, read, save

SEALED = "66250f3a2896c96b4cffa8ca47e046ccf940b0f37c4aea0230c5037f08df248d"
UNIT = 1<<62


def bank(primes,info):
    sys.path.insert(0,str(HERE.parent/"fields"))
    from calibration import grid,box,matrix,ctx,R
    ctx.prec = 256
    table = [[] for _ in primes]
    labels = []
    for d,n in zip(info["fields"],info["sizes"],strict=True):
        W = matrix(d,n)
        counts = [box(f,primes[-1]) for f in grid(d)]
        labels += [d]*n
        for row,p in zip(table,primes,strict=True):
            a,*b = (c.get(p,0) for c in counts)
            need(a+2*sum(b)==(2 if pow(-d,(p-1)//2,p)==1 else 0),"splitting")
            # Coefficient of half the character L-series. W acts on
            # the principal-minus-class differences in the critical table.
            for w in W:
                val = sum(x*(a-y) for x,y in zip(w,b,strict=True))/2
                t = int((UNIT*val+R(1)/2).floor().unique_fmpz())
                need(abs(val*UNIT-t)<1 and abs(t)<=UNIT,"enclosure")
                need((a==sum(b)==0) if t==0 else abs(t)>1,"sign")
                row.append(t)
    order = info["order"]
    groups = [labels[i] for i in order]
    return dict(prime=[[row[i] for i in order] for row in table],field=groups)


def run():
    need(pin("records.json")==SEALED,"capture seal")
    key = read("../entropy/menu_key")
    need(key["public"]==pin("../entropy/menu.json"),"binding")
    primes = [p for p in range(4097,8192,2)
              if all(p%q for q in range(3,isqrt(p)+1,2))][:256]
    need(len(primes)==256,"prime census")
    rng = Random(int(SEALED,16))
    panels = []
    for info in key["info"]:
        panel = bank(primes,info)
        panel["blind"] = [[rng.choice([-1,1]) for _ in panel["field"]] for _ in range(32)]
        panels.append(panel)
    save("queries",dict(origin=SEALED, primes=primes, panels=panels,
                        scale=UNIT,key=pin("../entropy/menu_key.json")))
    print(primes[0],primes[-1],pin("queries.json"))


if __name__=="__main__":
    run()
