"""Replay the smaller sensor and check which linear prices actually require each time.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sites262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import acb,arb,arb_mat,ctx

from double261 import X,Y,H,E,N,ball,bounds,SCALE,cache
from offer262 import C,D,basis
from fan262 import speeds,circle,UNIT
from grade254 import load,check
from peel227 import need,lock,digest,encoded,save,mode

SRC = ("BASIS262.md","sites262.py","fan262.py","fan262.json","coherent262.json",
       "coherent262.py","sitesreview262.json","offer262.json","rays262.json","offer262.py","double261.py","grade254.py")
HIGH = 10**36


def codec(quotes):
    # Fixed catalogue of time indices and dual multipliers. Charge
    # all three fields even though a repeat user can cache two of them.
    ids = sorted({j for q in quotes for j,n in q["dual"]})
    need(len(ids)<1024 and max(ids)<N and min(ids)>=0,"Time field")
    ranks = {j:i for i,j in enumerate(ids)}
    def signed(n,w):
        need(-2**(w-1)<=n<2**(w-1),"Field")
        return f"{n+2**(w-1):0{w}b}"
    def stream(bits):
        coded = int(bits+"0"*((-len(bits))%8),2).to_bytes((len(bits)+7)//8,"big")
        raw = "".join(format(i,"08b") for i in coded)[:len(bits)]
        need(raw==bits,"Packing")
        return raw,dict(bits=len(bits),stored=8*len(coded),sha256=digest(coded))
    s,i = stream("".join(f"{j:014b}" for j in ids))
    recovered = [int(s[k:k+14],2) for k in range(0,len(s),14)]
    need(recovered==ids,"Order")
    with cache().open("rb") as tape:
        def tick(j):
            tape.seek(8*j)
            raw = tape.read(8)
            need(len(raw)==8,"Short tape")
            return int.from_bytes(raw,"little",signed=True)
        t,o = stream("".join(signed(tick(j),63) for j in recovered))
    readings = {j:int(t[63*k:63*k+63],2)-2**62 for k,j in enumerate(recovered)}
    # The first version's signed 32-bit field overflowed for the two
    # amplitude certificates. A uniform signed 34-bit field suffices.
    peak = max(abs(n) for q in quotes for j,n in q["dual"])
    need(2**32<=peak<2**33,"Changed width")
    d,w = stream("".join(f"{ranks[j]:010b}"+signed(n,34) for q in quotes for j,n in q["dual"]))
    pairs = [[recovered[int(d[k:k+10],2)],int(d[k+10:k+44],2)-2**33]
             for k in range(0,len(d),44)]
    prices = [dict(dual=pairs[k:k+139]) for k in range(0,len(pairs),139)]
    need(len(prices)==10 and all(t["dual"]==q["dual"] for t,q in zip(prices,quotes,strict=True)),
         "Dual codec")
    return readings,prices,dict(schedule=i,observations=o,proof=w,units=27*len(ids),
                                total=sum(v["stored"] for v in (i,o,w)),sites=len(ids))


class Frame:
    def __init__(self):
        a,f,_,_,ps = basis()
        ctx.prec,ctx.threads = 288,1
        self.ps,self.a,self.f = ps,a,f
        self.z = acb(ball(7-X),-ball(Y))
        self.u = {p:(self.z*f[p]).exp() for p in ps}
        self.a2 = sum(t*f[m]**2 for m,t in a.items())/2
        self.a3 = -sum(t*f[m]**3 for m,t in a.items())/6
        self.base = {m:t*(-self.z*f[m]).exp() for m,t in a.items()}

    def sensor(self,j):
        tau = acb(0,-ball(H*j))
        phi = {m:(tau*w).exp() for m,w in self.f.items()}
        g = sum(t*phi[m] for m,t in self.base.items())
        need(abs(g)>arb(99)/100,"Linearization")
        return g,phi

    def row(self,j):
        g,phi = self.sensor(j)
        return [(phi[p]/g).real for p in self.ps]

    def price(self,k):
        if k>=8:
            return [self.u[p].real/C if k==8 else self.u[p].imag/C for p in self.ps]
        rot = acb(0,-arb.pi()*k/8).exp()
        return [(rot*self.u[p]*(self.f[p]+self.a3/self.a2)/(2*self.a2)).real/C
                for p in self.ps]


def sparse(readings,prices):
    # No full-grid posterior, solution, file or hidden samples.
    f = Frame()
    for j,tick in readings.items():
        g,_ = f.sensor(j)
        need(abs(abs(g).log()-arb(tick-SCALE)/SCALE)<=arb(1)/(2*SCALE),"Not baseline")
    need(set(readings)=={j for t in prices for j,n in t["dual"]},"Missing row")
    speed,base,dual = speeds(f.a,f.f,f.u,f.ps,prices,f.z,f.a2,f.a3)
    _,small = circle(f.a,f.f,f.u,arb(48)/1000,f.a2,f.a3,speed,base)
    excess,big = circle(f.a,f.f,f.u,arb(1)/5,f.a2,f.a3,speed,base)
    return dict(dual=dual,inner=small,outer=big,upper=bounds(2*(speed+excess),UNIT)[1])


def lower(readings):
    # Lower test only. Proposals and roots never enter sparse().
    f = Frame()
    v = {p:ball(F(z,D)*F(49999,50000)) for p,z in
         zip(f.ps,load("offer262.json")["primal"],strict=True)}
    for j,tick in readings.items():
        g,phi = f.sensor(j)
        d = ball(E)*sum(t*phi[p] for p,t in v.items())
        for y in (g+d,g-d):
            need(abs(abs(y).log()-arb(tick-SCALE)/SCALE)<ball(E),"Unbound witness")
    return load("coherent262.json")["summary"]["midpoint_lower"]


def solve(f,k,prices,bank):
    active = [j for j,y in prices["dual"]]
    n = len(f.ps)
    need(len(set(active))==len(active)==n,"Not a square support")
    sign = [1 if v>0 else -1 for j,v in prices["dual"]]
    B = arb_mat([bank[j] for j in active])
    inv = B.inv()
    identity = arb_mat([[int(i==j) for j in range(n)] for i in range(n)])
    need((B*inv).contains(identity),"Inverse enclosure")
    s = arb_mat([[x] for x in sign])
    c = arb_mat([[x] for x in f.price(k)])
    x = inv*s
    y = inv.transpose()*c
    need((B*x).contains(s) and (B.transpose()*y).contains(c),"Equality")
    signed = [t*q for t,q in zip(sign,y.entries(),strict=True)]
    interior = 1-max(abs(t).upper() for t in x.entries())
    margin = min(t.lower() for t in signed)
    need(interior>0 and margin>0,"Box or signed support")
    value = (c.transpose()*x)[0,0]
    need(value.overlaps(sum(signed)),"Duality")
    # Deleting tight row j permits a step along sign[j]*inv[:,j].
    # Every remaining sensor coefficient is strictly below 100/99.
    cost = max(sum(abs(inv[i,j]) for i in range(n)).upper() for j in range(n))
    return x.entries(),set(active),dict(box=interior,multiplier=margin,
                                       optimum=value,change=cost*100/99)


def exact(prices):
    # Full design only, no use of any readings. One pass through
    # the remaining design tests all ten candidate primal solutions.
    f = Frame()
    subset = sorted({j for t in prices for j,v in t["dual"]})
    bank = {j:f.row(j) for j in subset}
    tests,certs = [],[]
    for k,t in enumerate(prices):
        try:
            x,s,record = solve(f,k,t,bank)
        except (ZeroDivisionError,ValueError) as exc:
            certs.append(dict(index=k,accepted=False,reason=str(exc)))
            continue
        tests.append((k,x,s,record))
    hits = set()
    if tests:
        mat = arb_mat([x for _,x,_,_ in tests]).transpose()
        slack = [arb(1) for _ in tests]
        for start in range(0,N,128):
            ids = range(start,min(start+128,N))
            vals = arb_mat([bank[j] if j in bank else f.row(j) for j in ids])*mat
            for col,(_,_,active,_) in enumerate(tests):
                slack[col] = min([slack[col]]+[(1-abs(vals[i,col])).lower()
                                 for i,j in enumerate(ids) if j not in active])
        for (k,_,s,t),other in zip(tests,slack,strict=True):
            if not other>0:
                certs.append(dict(index=k,accepted=False,reason="Absent strict slack"))
                continue
            step = min(other,t["box"])/(2*t["change"])
            loss = step*t["multiplier"]
            need(loss>0 and t["change"]>0,"Deletion")
            a = dict(index=k,accepted=True,slack=bounds(other,HIGH)[0],
                     deletion=bounds(loss,HIGH)[0],step=bounds(step,HIGH)[0],
                     optimum=bounds(t["optimum"],HIGH),box=bounds(t["box"],HIGH)[0],
                     minimum_price=bounds(t["multiplier"],HIGH)[0],
                     gain=bounds(t["change"],HIGH)[1])
            need(min(a["step"],a["deletion"])>0,"Precision")
            hits |= s
            certs.append(a)
    passed = [t for t in certs if t["accepted"]]
    return dict(results=sorted(certs,key=lambda r:r["index"]),unit=HIGH,verified=len(passed),
                needed=len(hits),deletions=len(passed)*len(f.ps),grid=N,
                smallest=min([t["deletion"] for t in passed],default=0))


def run():
    record = load("rays262.json")
    check(record["inputs"])
    readings,prices,bill = codec(record["quotes"])
    upper = sparse(readings,prices)
    witness = lower(readings)
    prior = load("fan262.json")
    check(prior["inputs"])
    match = (all(upper[k]==prior[k] for k in ("dual","inner","outer")) and
             upper["upper"]==prior["summary"]["diameter"] and witness==prior["summary"]["witness"])
    print("Sparse",bill,"same bound",match,flush=True)
    opt = exact(prices)
    summary = dict(equal=match,all_bases=opt["verified"]==10,
                   support=opt["needed"]==bill["sites"]==603,upper=upper["upper"],
                   witness=witness,unit=UNIT,minimum=opt["needed"],smallest=opt["smallest"])
    print("Basis check",summary,flush=True)
    return dict(summary=summary,sparse=upper,cost=bill,optima=opt,schedule=sorted(readings))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("sites262.json",encoded(dict(inputs=src,**run())),write)
