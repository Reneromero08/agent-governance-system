"""Hurwitz sums and independent character calls. No access from either reader.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *
from flint import dirichlet_char
from math import gcd

def completed(q,r,s):
    a=(s+1)/2
    factor=acb(q/pi)**a*a.gamma()*acb(q)**(-s)
    return [complex_box(factor*(s.zeta(arb(n)/q)-s.zeta(1-arb(n)/q))) for n in r]

def probe():
    offers=[]
    truth=[]
    for (q,r),row in zip(get("secret"),get("law"),strict=True):
        packet=[]
        out=[]
        for s in points():
            x=completed(q,r,1-s)
            y=completed(q,r,s)
            packet.append([x,[y[i] for i in row["ask"]]])
            out.append(y)
        offers.append(packet)
        truth.append(out)
    record("offer",offers)
    record("truth",truth)

def ok(x,y):
    t=abs(x-y)
    need(t<tol or t>tol,"cutoff")
    return bool(t<tol)

def score_char(q,rows):
    allodd=[j for j in range(1,q) if gcd(j,q)==1 and dirichlet_char(q,j).parity()]
    need([z["id"] for z in rows]==allodd,"omitted")
    items=[]
    for z in rows:
        c=dirichlet_char(q,z["id"])
        gauss=sum(c(a)*acb(0,2*pi*a/q).exp() for a in range(q))
        w=gauss/acb(0,arb(q).sqrt())
        values=[c.l_function(s) for s in points()]
        def test(k):
            return [ok(value(t[k]),v) for t,v in zip(z["values"],values,strict=True)]
        items.append(dict(id=z["id"],f=int(c.conductor()),real=bool(c.is_real()),
                          primitive=bool(c.is_primitive()),predicted=z["closed"],
                          root=ok(value(z["root"]),w),dual=z["dual"],self=z["self"],
                          full=test("full"),blind_self=test("self"),
                          reference=list(map(complex_box,values))))
    return items

def summary():
    names=["secret","law","decoded","back","pred","truth","gas","roots"]
    report=[]
    for label,law,decoded,back,pred,truth,gas,roots in zip(*map(get,names),strict=True):
        q,r=label
        m=len(r)
        d=len(law["ask"])
        unseen=[i for i in range(m) if i not in law["ask"]]
        x=columns(back)
        def spatial(M,offset=0):
            return sum(ok(M[(i+offset)%m,j],x[i,j]) for i in unseen for j in range(3))
        def gas_hits(k,offset=0):
            return sum(ok(value(f[k][(i+offset)%m]),value(t[i]))
                       for f,t in zip(gas,truth,strict=True) for i in unseen)
        c=score_char(q,roots)
        report.append(dict(q=q,m=m,d=d,decoded=label==decoded,k=law["k"],
            expected=sum(not v["primitive"] for v in c),characters=c,
            spatial=[spatial(unpackmat(t)) for t in pred]+[spatial(unpackmat(pred[0]),1)],
            gas=[gas_hits(j) for j in range(3)]+[gas_hits(0,1)]))
    report.sort(key=lambda v:v["q"])
    for z in report:
        print(*[z[k] for k in ["q","m","d","expected","decoded","spatial","gas"]])
    record("scores",report)

if __name__=="__main__":
    if sys.argv[1]=="probe":
        probe()
    else:
        summary()
