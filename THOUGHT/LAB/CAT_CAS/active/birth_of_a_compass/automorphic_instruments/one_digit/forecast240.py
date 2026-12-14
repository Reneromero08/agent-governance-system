"""Predict robust matching from independent boxes, with explicit scalar adversaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from itertools import combinations,product
from bound235 import pins,load
from companion240 import PLAN
from peel227 import need,mode,save,encoded
from read235 import UNIT as T

OPTIONS = load("bound236.json")["options"]
READERS = load("bound235.json")["readers"]
ARMS = {"original":(0,5),"single":(7,),"wide":(7,6)}
SRC = (PLAN,"companion240.json","companion240.py","forecast240.py","bound235.json",
       "bound236.json","read235.py","peel227.py")


def widths(r):
    return r["x"]["high"]["ceiling"]*10**6,min(q["cap"] for q in r["y"])


AX,AY = widths(READERS[0])
H,Y = widths(READERS[1])


def slopes(menu):
    return [(0,Y)]+[(OPTIONS[k]["c"],OPTIONS[k]["cap"]) for k in menu]


def design(menu):
    # x,y in ticks, c in ticks per unit. Relative to a unit displacement
    # in x, y can move by s to keep every linked reading inside its bound.
    lines = slopes(menu)
    (c,e),(d,f) = min(combinations(lines,2),key=lambda p:
                      Q(p[0][1]+p[1][1],abs(p[0][0]-p[1][0])))
    r = Q((e+f)*T,abs(c-d))
    s = -Q(c*f+d*e,T*(e+f))
    need(all(abs(Q(a,T)+s)*r<=b for a,b in lines),"Active strips")
    return r,s


def references(rows):
    out = []
    for row in rows:
        g = row["gaps"]
        out.extend([g,[[-h,-l] for l,h in g]])
    need(len(out)==32 and all(-4*T<=l<=h<=4*T for r in out for l,h in r),"Shell")
    return out


def dot(p,c):
    return p[1]+Q(c,T)*p[0]


def measures(p,menu):
    # Bob x, Alice x and y, Bob y (tightest prefix), then the mixed pilots.
    return [p[0],*p,*(dot(p,c) for c,_ in slopes(menu))]


def caps(menu):
    return [H,AX,AY,*(e for c,e in slopes(menu))]


def center(row):
    return [Q(l+h,2) for l,h in row]


def swap(rows,menu,i,j):
    # Keep Alice and all non-x measurements with their original y packet.
    # Exchange x alone. Columns get distinct integer centers even when
    # the clean responses are equal. Every enclosure corner is checked.
    r,s = design(menu)
    mid = [center(row) for row in rows]
    alt = [list(z) for z in mid]
    for a,b in ((i,j),(j,i)):
        dx = (mid[b][0]-mid[a][0])*r/(H+r)
        alt[a] = [mid[a][0]+dx,mid[a][1]+s*dx]
    if any(abs(t)>4*T for p in alt for t in p):
        return None
    errors = caps(menu)
    cert = []
    for a,(row,p) in enumerate(zip(rows,mid,strict=True)):
        other = measures(alt[a],menu)
        if a in (i,j):
            other[0] = alt[i+j-a][0]
        actual = measures(p,menu)
        # a mod 32 pins distinct reports per column.
        obs = [a+32*round((u+v-2*a)/64) for u,v in zip(actual,other,strict=True)]
        for clean in [other,*(measures(point,menu) for point in product(*row))]:
            if any(abs(x-y)>e for x,y,e in zip(obs,clean,errors,strict=True)):
                return None
        if a in (i,j):
            cert.append(dict(index=a,observed=obs,alternative=list(map(str,alt[a]))))
    return cert


def pairs(rows,menu):
    r,s = design(menu)
    diameter = 2*(H+r)
    linked = r<=AX and abs(s)*r<=AY
    danger,border,certs = [],[],[]
    for i,j in combinations(range(len(rows)),2):
        (a,b),(c,d) = rows[i][0],rows[j][0]
        if max(0,c-b,a-d)>diameter:
            continue
        danger.append((i,j))
        if max(d-a,b-c)>diameter:
            border.append((i,j))
        elif linked:
            cert = swap(rows,menu,i,j)
            if cert:
                certs.append(cert)
    return dict(menu=menu,radius=str(r),shift=str(s),diameter=str(diameter),
                alice=linked,pairs=danger,border=border,witnesses=certs)


def containing(edges):
    graph = set(map(tuple,edges))
    return [i for i,t in enumerate(combinations(range(32),3))
            if any(p in graph for p in combinations(t,2))]


def run(write):
    rows = references(load("companion240.json")["rows"])
    ranking = sorted((design(p)[0],p) for p in combinations(range(8),2))
    need(ranking[0][1]==(6,7) and ranking[0][0]<ranking[1][0],"Best pair")
    out = {}
    for k,menu in ARMS.items():
        h = pairs(rows,menu)
        warned = containing(h["pairs"])
        exposed = containing([[r["index"] for r in v] for v in h["witnesses"]])
        need(set(exposed)<=set(warned),"Witness beyond threshold")
        h.update(safe=4960-len(warned),exposed=len(exposed),open=len(warned)-len(exposed))
        out[k] = h
        print(k,"diameter",float(Q(h["diameter"])/T),"pair flags",len(h["pairs"]),
              "border",len(h["border"]),"integer witnesses",len(h["witnesses"]),
              "triples",h["safe"],h["exposed"],h["open"])
    save("forecast240.json",encoded(dict(inputs=pins(*SRC),arms=out,
        ranking=[(str(r),p) for r,p in ranking],widths=[AX,AY,H,Y])),write)


if __name__=="__main__":
    run(mode())
