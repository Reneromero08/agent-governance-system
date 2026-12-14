"""Choose a common rank or an aggregate orientation without access to paired state labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
from fractions import Fraction as Q
from flint import arb,ctx
from blind232 import setup,read
from blind233 import read_bob
from peel227 import HERE,encoded,mode,need,digest,lock,save

T = 10**12
LOG = 10**14
SRC = ("UNLABELED_PLAN234.md","blind234.py","bound234.json","instrument233.json",
       "panel234.py","blind232.py","blind233.py","search232.py","angular229.py","peel227.py")


def sign(x):
    return int(x>0)-int(x<0)


def balances(x):
    # Twice each outer-to-inner average, including the middle if odd.
    y = sorted(x)
    return [y[i]+y[-1-i] for i in range((len(x)+1)//2)]


def send(x,t):
    # Positive coordinate, or a single fallback symbol.
    a = balances(x)
    i = max(range(len(a)),key=a.__getitem__)
    return i+1 if a[i]>2*t else 0


def receive(y,t,symbol):
    b = balances(y)
    if symbol:
        return sign(b[symbol-1])
    v = max(b,key=abs)
    return -sign(v) if abs(v)>4*t else 0


def ranking(x):
    return sorted(range(len(x)),key=lambda i:-abs(x[i]))


def request(y,t):
    order = ranking(y)
    v = [abs(y[i]) for i in order]
    return [j for j,x in enumerate(v) if x>t and
            (j==0 or v[j-1]-x>2*t) and (j+1==len(v) or x-v[j+1]>2*t)]


def choices(x,y,t):
    need(len(x)==len(y)>0,"Same population")
    a,b = ranking(x),ranking(y)
    # With one bit, Alice always uses her highest absolute gap.
    # With a rank request, Bob can ask for any isolated rank.
    isolated = request(y,t)
    rank = isolated[0] if isolated else -1
    pair = [a[rank],b[rank]] if isolated else []
    local = sign(x[pair[0]])*sign(y[pair[1]]) if isolated else 0
    msg = send(x,t)
    # Unsafe control breaks ties by choosing the most positive local row.
    u,v = max(range(len(x)),key=x.__getitem__),max(range(len(y)),key=y.__getitem__)
    # Diagnostic with access to both lists. No part of this reaches send or receive.
    feasible = [s for s in (1,-1) if max(abs(j-k) for j,k in
                zip(sorted(x),sorted(s*w for w in y),strict=True))<=t]
    return dict(top=local if rank==0 else 0,rank=rank,ids=pair,requested=local,
                count=len(isolated),message=msg,collective=receive(y,t,msg),
                oracle=feasible[0] if len(feasible)==1 else 0,feasible=feasible,
                unsafe_ids=[u,v],unsafe=sign(x[u])*sign(y[v]))


def both(x,y,t):
    return [choices(x,[s*v for v in y],t) for s in (1,-1)]


def old_read(rows,ms,data):
    a,b = rows
    ops = setup(data["alice"]["design"])
    x = []
    for row in a:
        _,v,w = read([arb(j)/LOG for j in row],ops)
        z = (v-w)*T
        k = int((z.mid()+arb(1)/2).floor().unique_fmpz())
        need(abs(z-k)<1,"Output uncertainty")
        x.append(k)
    f = data["bob"][4]
    y = [read_bob({(1000,m):v for m,v in zip(ms,row,strict=True)},f)[0] for row in b]
    # One extra tick for the final rounding of each reader.
    t = (2*data["alice"]["bounds"]["history"][-1]+f["bounds"]["radius"])//10**6+3
    return dict(x=x,y=y,t=t,arms=both(x,y,t))


def differences(layout,logs,offset):
    # Apply the signed row to the two reports. Stress pushes each
    # estimate toward zero with the extreme pair of opposing log errors.
    q = layout["q"]
    price = abs(q)*(arb(95)/10**7).atanh()
    pressure = int((price.mid()+arb(1)/2).floor().unique_fmpz())
    need(abs(price-pressure)<1,"Pressure")
    x = [round(Q(q*(v[offset]-v[offset+1]),2*LOG)) for v in logs]
    return x,[z-sign(z)*pressure for z in x]


def forecast(rows,bounds):
    out = {}
    for i,name in enumerate(("low","high")):
        a,b = bounds["designs"][name]["readers"]
        x,u = differences(a,rows[0],2*i)
        y,v = differences(b,rows[1],2*i)
        t = (a["ceiling"]+b["ceiling"])*10**6
        out[name] = dict(clean=both(x,y,t),stress=both(u,v,t))
    return out


def transfer(logs,ms,filters):
    # Two possible frames. Apply exactly the calibration decision as
    # multiplier on this table, abstaining on a zero decision.
    return [[[read_bob({(1000,m*s):x for m,x in zip(ms,row,strict=True)},r)
              for r in filters] for row in logs] for s in (1,-1)]


def run(write):
    ctx.prec,ctx.threads = 256,1
    src = {k:digest(lock(k)) for k in SRC}
    raw = (HERE/"panel234.json").read_bytes()
    src["panel234.json"] = digest(raw)
    panel = json.loads(raw)
    need(panel["ticks"]==LOG and all(src[k]==v for k,v in panel["inputs"].items() if k in src),
         "Input changes")
    b = json.loads(lock("bound234.json"))
    d = json.loads(lock("instrument233.json"))
    old = [old_read(a,panel["old_indices"],d) for a in panel["old"]]
    out = [forecast(g,b) for g in panel["panels"]]
    query = {k:transfer(panel[k],panel["transfer_indices"],d["bob"][5:])
             for k in ("fresh","picard")}
    packet = encoded(dict(inputs=src,ticks=T,old=old,groups=out,transfer=query))
    save("blind234.json",packet,write)
    print(len(out),"groups",digest(packet))


if __name__=="__main__":
    run(mode())
