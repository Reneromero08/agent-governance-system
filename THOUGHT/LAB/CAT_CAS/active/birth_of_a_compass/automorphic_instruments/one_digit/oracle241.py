"""What could a perfect observation of each y packet still fail to identify?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh oracle241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from itertools import product
from flint import ctx
from bound235 import load,pins
from forecast241 import T,C,E,P,I,triples
from read235 import reverse
from common236 import overlap
from screen241 import rows,prepare,PLAN,SRC as base
from colour238 import ranks
from select240 import alphabet
from peel227 import need,digest,save,encoded,mode,HERE

SRC = (*base,"screen241.json","oracle241.py")


def cells(interval,xs):
    # Split at all closed endpoints. Keep a doubled integer representative
    # of each attainable mask, including single-point cells and gaps.
    l,h = interval
    if h<l:
        return {}
    pts = sorted({l,h}|{w for x in xs for w in x if l<=w<=h})
    samples = [2*w for w in pts]+[a+b for a,b in zip(pts,pts[1:])]
    result = {}
    for t in samples:
        m = tuple(i for i,(a,b) in enumerate(xs) if 2*a<=t<=2*b)
        if m:
            result.setdefault(m,t)
    return result


def spectrum(obs,paid):
    # The only inputs are unlabelled measurements. The hypothetical oracle
    # reveals each y packet, including its sign, Alice row and pilot identity.
    alice,x,y = obs
    need(len(paid)==1 and paid[0][0]==7,"First only")
    x,y = [[r[i] for i in ranks([l+h for l,h in r])] for r in (x,y)]
    z = sorted(paid[0][1])
    xs = [(C*a,C*b) for a,b in x]
    seen = {}
    cells_seen = 0
    for rev,u,q in product((False,True),I6,I6):
        rows = []
        for j in I:
            ax,ay = alice[P[q][j]]
            if rev:
                ax,ay = reverse(ax),reverse(ay)
            lo,hi = overlap(ay,y[j])
            if lo>hi:
                break
            v = z[P[u][j]]
            a,b = overlap((C*ax[0],C*ax[1]),(T*(v-E-hi),T*(v+E-lo)))
            row = cells((a,b),xs)
            if not row:
                break
            rows.append(row)
        if len(rows)!=3:
            continue
        for masks in product(*rows):
            links = [i for i,p in enumerate(P) if all(k in masks[p[k]] for k in I)]
            if not links:
                continue
            cells_seen += 1
            for bit in (0,1):
                outcomes = [p for p in links if alphabet(p,u)[0]==bit]
                if not outcomes:
                    continue
                key = bit,u,tuple(outcomes)
                seen.setdefault(key,dict(neg=rev,alice=q,masks=masks,
                                values=[rows[j][masks[j]] for j in I]))
    need(seen,"No possible oracle")
    sizes = sorted({len(l) for _,_,l in seen})
    return dict(sizes=sizes,cells=cells_seen,
                possible=[[bit,u,links,w] for (bit,u,links),w in sorted(seen.items())])


I6 = range(6)


def run(write):
    ctx.prec,ctx.threads = 192,1
    seed = digest((HERE/PLAN).read_bytes())
    out = {}
    for k,v in load("screen241.json")["results"].items():
        g = k.removesuffix("_stress")
        data = rows(g)
        out[k] = {}
        for idx,t in enumerate(triples(g)):
            if idx not in v["buys"]:
                continue
            b,z = prepare([data[j] for j in t],g+str(idx),seed,(7,),k.endswith("_stress"))
            answer = spectrum(b,z)
            # The union over exact refinements must recover the full original support.
            full = {(i,word[0]) for i,seq in v["details"][str(idx)]["report"]["links"]
                    for word in seq}
            got = {(i,u) for bit,u,w,_ in answer["possible"] for i in w}
            need(full==got,"Oracle partition")
            out[k][idx] = answer
            print(k,idx,"sizes",answer["sizes"],"cells",answer["cells"])
    save("oracle241.json",encoded(dict(inputs=pins(*SRC),results=out)),write)


if __name__=="__main__":
    run(mode())
