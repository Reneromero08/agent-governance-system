"""Check disjoint one-pair decoders for anonymous orientation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
from flint import ctx
from instrument233 import budget
from peel227 import HERE,digest,encoded,mode,need,save

# Positive m, height in thousandths, signed row in trillionths, ceiling in millionths.
# Alice and Bob see no common absolute angular index at any stage.
ROWS = {"low":((128,2449,-138396582879344,26320),(16,1866,-127169376224888,23100)),
        "high":((128,48993,-129034482806810,15550),(4,48789,137881422850552,14150))}
N = (3,4,8,16,32,48,50)
REPEAT = 12
SRC = ("bound234.py","instrument233.py","instrument233.json","search232.py",
       "height231.py","bound232.py","budget229.py","peel227.py")


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest((HERE/k).read_bytes()) for k in SRC}
    old = json.loads((HERE/"instrument233.json").read_bytes())
    transfer = old["bob"][5:]
    avoid = {m for row in transfer for m,_ in row["row"]}
    out = {}
    for name,p in ROWS.items():
        info = []
        for m,t,q,c in p:
            need(m not in avoid,"Transfer index overlap")
            b = budget(t,(2,1),[(m,q)])
            # Allow one tick of rounding on the final gap.
            need(b["radius"]+10**6<c*10**12,"Gap bound")
            info.append(dict(m=m,t=t,q=q,ceiling=c,budget=b))
        A,B = [u["ceiling"] for u in info]
        cost = 2*(A+B)+B
        s = 125000 if name=="low" else 80000
        nmax = 4*10**6//s
        need(max(A+B+A,cost)<s and p[0][0]!=p[1][0],"Missing margin")
        out[name] = dict(readers=info,cost=cost,promise=s,through=nmax)
        print(name,[(r["m"],r["t"],r["budget"]["radius"]/1e18) for r in info],cost,s,nmax)
    save("bound234.json",encoded(dict(inputs=src,unit=10**6,designs=out)),write)


if __name__=="__main__":
    run(mode())
