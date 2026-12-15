"""Learn a two-line transfer on synthetic local factors and seal odd-only forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh transfer252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
import json
from math import isqrt, log

import numpy as np

from curiosity251 import NOISE, SCALE as U, support
from peel227 import digest, encoded, lock, mode, need, save
from quiet251 import dense

TARGETS = {13:(3,2), 17:(4,1), 29:(5,2)}
P = 10**15
D = P*U
INPUT = ("PLAN252.md","transfer252.py","curiosity251.py","quiet251.py",
         "dense251.txt","waves251.json")


def angle(z,n):
    a,b = z
    c,s = 1,0
    for _ in range(n):
        c,s = c*a-s*b,s*a+c*b
    t = (a*a+b*b)**(n//2)
    return F(c,t),F(s,t)


def fit(rows):
    # Test every one- and two-column support. Reject ambiguous decoders.
    names = ("one","S","T","R","SR","ST","TR","S2","R2")
    cols = list(zip(*(x for x,_ in rows)))
    y = [v for _,v in rows]
    for size in (1,2):
        answers = []
        for indices in combinations(range(len(cols)),size):
            a = cols[indices[0]]
            i = next(j for j,v in enumerate(a) if v)
            if size==1:
                w = [y[i]/a[i]]
            else:
                b = cols[indices[1]]
                j = next((k for k in range(len(y)) if a[i]*b[k]!=b[i]*a[k]),None)
                if j is None:
                    continue
                det = a[i]*b[j]-a[j]*b[i]
                w = [(b[j]*y[i]-b[i]*y[j])/det,(a[i]*y[j]-a[j]*y[i])/det]
            if all(w) and all(sum(x[j]*t for j,t in zip(indices,w,strict=True))==v
                              for x,v in rows):
                answers.append({names[j]:t for j,t in zip(indices,w,strict=True)})
        if answers:
            need(len(answers)==1,"Ambiguous fit")
            return answers[0]
    raise ArithmeticError("No sparse fit")


@cache
def discover(p,n):
    c,s = angle((2,1),n)
    d,e = angle(TARGETS[p],n)
    rows = []
    for a,b,u,v in product(range(-2,3),repeat=4):
        if a==b:
            continue
        S,T,R = F(a+b),F(u+v),F(u-v,a-b)
        X = (F(1),S,T,R,S*R,S*T,T*R,S**2,R**2)
        f = (u-v)*e/((a-b)*s)
        k = (a*a-b*b)*2*s*c/((a-b)*s)
        g = ((a*u-b*v)*(s*d+c*e)+(a*v-b*u)*(s*d-c*e))/((a-b)*s)
        rows.append((X,f,g-k*f,a>b))
    rules = []
    for i in (1,2):
        rule = fit([(r[0],r[i]) for r in rows if r[-1]])
        need(all(sum(x*w for x,w in zip(r[0],
                 [rule.get(k,0) for k in ("one","S","T","R","SR","ST","TR","S2","R2")],
                 strict=True))==r[i] for r in rows if not r[-1]),"Conjugation")
        rules.append(rule)
    f,g = rules
    need(set(f)=={"R"} and set(g)=={"T","SR"},"Unsupported transfer")
    return f["R"],g["T"],g["SR"]


def quant(row):
    v = [round(float(x)*P) for x in row]
    v[0] = -sum(v[1:])
    return tuple(v)


@cache
def line(r,extra=False):
    sigma,m = (5,768) if extra else (4,1535)
    t = np.arange(m)/(1 if extra else 2)
    x = support()
    f = .5*np.log(x)
    ok = (x==1) | (abs(f-.5*log(r))<19/768)
    H = np.cos(np.outer(t,f[ok]))
    w = np.kaiser(2*m-1,17)[m-1:]
    w[0] *= .5
    j = int(np.flatnonzero(x[ok]==r)[0])
    v = np.linalg.pinv(H*np.sqrt(w[:,None]),rcond=1e-10)[j]*np.sqrt(w)
    return quant((v-v.mean())*r**(sigma/2))


@cache
def moments():
    a,b = dense(4,64)
    return [(quant(row),round(float(z)*P)) for row,z in zip(a[1:],b[1:],strict=True)]


def read(w,x,b=0):
    return F(sum(a*y for a,y in zip(w,x,strict=True))+b*U,D)


@cache
def width(w):
    return F(sum(map(abs,w))*NOISE,D)


def packet(x):
    # Integral unknown gain is exact even for the rounded reader.
    w = list(moments())+[(line(r),0) for p in TARGETS for r in (p/5,p)]
    z = [read(a,x,b) for a,b in w]
    before = digest(encoded(x))
    shift = 7919*U
    for j in range(len(x)):
        x[j] += shift
    need(z==[read(a,x,b) for a,b in w],"Gain")
    for j in range(len(x)):
        x[j] -= shift
    need(before==digest(encoded(x)),"Restoration")
    return before


def mul(a,b):
    t = [x*y for x in a for y in b]
    return min(t),max(t)


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def span(z,e):
    return z-e,z+e


def root(d):
    y = isqrt(int(d*U*U))
    return F(y,U),F(y+1,U)


def rounded(x):
    return round(x*U)


def evaluate(p,x,extra=None,drop=False):
    (a,b),(c,d) = moments()
    S,Q = read(a,x,b),read(c,x,d)
    f,g = line(p/5),line(p)
    h,k,l = discover(p,64)
    R,G = read(f,x)/h,read(g,x)
    L = F(0) if drop else -l
    T = (G+L*S*R)/k
    rad = 2*Q-S*S
    if rad<=0:
        return {"pair":None,"box":None}
    se,qe = width(a),width(c)
    re = width(f)/abs(h)
    # T always comes from two lines in the same primary packet.
    tbox = mul(add(span(G,width(g)),mul((L,L),mul(span(S,se),span(R,re)))),(1/k,1/k))
    if extra is not None:
        alt = line(p/5,True)
        u = discover(p,24)[0]
        R,re = read(alt,extra)/u,width(alt)/abs(u)
    y = R*root(rad)[0]
    box = None
    low = rad-2*qe-2*abs(S)*se-se*se
    high = rad+2*qe+2*abs(S)*se
    if low>0:
        yy = mul((root(low)[0],root(high)[1]),span(R,re))
        box = []
        for z in (yy,(-yy[1],-yy[0])):
            lo,hi = add(tbox,z)
            box.append([int(lo*U//2),int(-((-hi*U)//2))])
    return dict(pair=[rounded((T+y)/2),rounded((T-y)/2)],total=rounded(T),
                gap=rounded(y),box=box)


def select(p):
    return (width(line(p/5,True))/abs(discover(p,24)[0]) <
            width(line(p/5))/abs(discover(p,64)[0]))


def predict(p,x,extra):
    f = line(p/5)
    clean = evaluate(p,x)
    out = dict(primary=clean,uncorrected=evaluate(p,x,drop=True),
               alternate=evaluate(p,x,extra) if select(p) else clean)
    for name,sign in (("plus",1),("minus",-1)):
        y = [z+sign*NOISE*((w>0)-(w<0)) for w,z in zip(f,x,strict=True)]
        out[name] = evaluate(p,y)
    return out


def run(write):
    inputs = {n:digest(lock(n)) for n in INPUT}
    x = [list(map(int,row.split())) for row in lock("dense251.txt").splitlines()]
    selected = [p for p in TARGETS if select(p)]
    if selected:
        v = json.loads(lock("waves251.json"))
        need((v["n"],v["scale"],v["budget"])==(24,U,768),"Alternate design")
        aux = [r["5"] for r in v["rows"]]
        del v
    else:
        aux = [None]*len(x)
    need(len(x)==76 and all(len(r)==1535 for r in x),"Primary shape")
    result = []
    for primary,other in zip(x,aux,strict=True):
        result.append(dict(digest=packet(primary),terms={
            p:predict(p,primary,other if p in selected else None) for p in TARGETS}))
    rules = {n:{p:list(map(str,discover(p,n))) for p in TARGETS} for n in (24,64)}
    out = dict(inputs=inputs,rules=rules,scale=U,selected=selected,rows=result,
               primary_cost=1535,alternate_cost=1535+768*bool(selected))
    data = encoded(out)
    save("sealed252.json",data,write)
    print(len(result),"levels, secondary for",selected,digest(data))


if __name__=="__main__":
    run(mode())
