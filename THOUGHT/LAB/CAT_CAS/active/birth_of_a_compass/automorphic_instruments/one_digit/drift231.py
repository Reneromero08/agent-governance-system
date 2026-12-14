"""Bound common scale errors and separate jitter in a full Gaussian product with Arb.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh drift231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


from flint import arb,acb,arb_mat,ctx
import numpy as np

from angular229 import STEPS
from budget229 import representatives,derivative,H,UNIT,up
from clocks230 import METHODS as PRIOR,plan
from peel227 import HERE,digest,encoded,mode,need,save

# t=1. Within a pair the two angular indices have the same residue modulo 8.
CHANNELS = {"compact":(-168,-40,-76,52),"wide":(56,184,-340,-212)}
CASES = (*PRIOR,*CHANNELS)
PARTS = 10**9
CAP = 3*UNIT//100
PINS = ("drift231.py","budget229.py","angular229.py","clocks230.py","clocks230.json","peel227.py")


def points(name):
    if name in CHANNELS:
        return tuple((a,arb(1)) for a in CHANNELS[name]),3
    s,k = plan(name)
    return tuple((12,j*arb.pi()/(30*arb(5).log())) for j in s),k


def column(p,sites):
    z = acb(*p)
    v = abs(z)
    q = z.conjugate()/v
    return [q**n*(acb(-6,-t)*v.log()).exp() for n,t in sites]


def matrix(sites,k):
    rows = [column(p,sites) for p in representatives(H)[:k]]
    A = arb_mat([[arb(1)]+[z[j].real for z in rows] for j in range(len(sites))])
    B = A.transpose()
    G = (B*A).inv()*B
    L = arb_mat([[G[i,j] for j in range(len(sites))] for i in range(1,k+1)])
    return L,rows


def reader(sites,k):
    # Floating implementation used only for forecasts and exploration.
    p = np.array([complex(*q) for q in representatives(H)[:k]])
    a,t = np.array([(a,float(t)) for a,t in sites]).T
    z = np.exp(-1j*np.outer(a,np.angle(p))-np.outer(6+1j*t,np.log(abs(p))))
    A = np.column_stack([np.ones(len(z)),z.real])
    L = np.linalg.solve(A.T@A,A.T)[1:]
    need(abs(L@A-np.eye(k+1)[1:]).max()<1e-9,"Projection")
    return L,z


def parity(sites):
    # If t is shared, a function of n modulo 8 lies in the span of the gain
    # and 1+i columns. The two split rows annihilate that entire span.
    return (len(sites)==4 and all(t==1 and n%4==0 for n,t in sites)
            and {n%8 for n,t in sites}=={0,4})


def timing(sites,L,cols):
    # Bound the t derivative at nominal positions per fitted prime. A single
    # weight applies at every position. The signed sum matters for scale drift.
    k = len(cols)
    m = len(sites)
    common = [arb(0)]*k
    independent = [arb(0)]*k
    curvature = arb(0)
    bins = 256
    for p,z in zip(representatives(H)[:k],cols,strict=True):
        w = abs(acb(*p)).log()
        r = abs(acb(*p))**-6
        curvature += w*w*r/(1-r)**2
        table = []
        for j in range(bins):
            x = arb(arb(4*j+2)/bins-2,arb(2)/bins)
            table.append([(q*(x-2*q)/(1-x*q+q*q)).imag*w*s[1] for q,s in zip(z,sites,strict=True)])
        projected = L*arb_mat(table).transpose()
        for i in range(k):
            if i==0 or p!=(1,1) or not parity(sites):
                common[i] += max(abs(projected[i,h]).upper() for h in range(bins))
            independent[i] += max(sum(abs(L[i,j]*row[j]) for j in range(m)).upper() for row in table)
    # Omitted powers are charged at the actual times, so only the fundamental
    # needs its derivatives. Bound the far tail directly at actual positions.
    local = [arb(0)]*k
    high = arb(1)/(H**4*(1-arb(H+1)**-6))
    for p in representatives(H)[k:]:
        v = abs(acb(*p))
        w = v.log()
        r = v**-6
        high += r*r/(1-r)
        curvature += w*w*r
        z = column(p,sites)
        u = [w*s[1]*q.imag for q,s in zip(z,sites,strict=True)]
        for i in range(k):
            local[i] += 2*abs(sum(L[i,j]*z[j].real for j in range(m)))
            common[i] += 2*abs(sum(L[i,j]*u[j] for j in range(m)))
            independent[i] += 2*sum(abs(L[i,j]*u[j]) for j in range(m))
    second = [curvature*sum(abs(L[i,j])*sites[j][1]**2 for j in range(m)) for i in range(k)]
    gain = [sum(abs(L[i,j]) for j in range(m)) for i in range(k)]
    return dict(common=list(map(up,common)),independent=list(map(up,independent)),
                quadratic=list(map(up,second)),fundamentals=list(map(up,local)),
                floor=[up(higher*(high+arb(1)/99999)) for higher in gain])


def ceildiv(n,d):
    return (n+d-1)//d


def error(row,ppb,kind):
    need(isinstance(ppb,int) and 0<=ppb<=PARTS and kind in ("common","independent"),"Clock units")
    k = row["k"]
    b = [row["fundamentals"][i]+row["floor"][i]+ceildiv(row[kind][i]*ppb,PARTS)
         +ceildiv(row["quadratic"][i]*ppb**2,PARTS**2) for i in range(k)]
    e = [2*UNIT]*k
    for _ in range(STEPS):
        e = [min(4*UNIT,b[i]+ceildiv(sum(a*v for a,v in zip(r,e,strict=True)),UNIT))
             for i,r in enumerate(row["lipschitz"])]
    return e[:3]


def radius(row,kind):
    lo,hi = 0,PARTS
    need(max(error(row,lo,kind))<=CAP<max(error(row,hi,kind)),"No bracket")
    while hi-lo>1:
        j = (lo+hi)//2
        if max(error(row,j,kind))>CAP:
            hi = j
        else:
            lo = j
    return dict(ppb=lo,inside=error(row,lo,kind),next=error(row,hi,kind))


def account(name):
    sites,k = points(name)
    L,z = matrix(sites,k)
    E = derivative(L,z,128)
    if parity(sites):
        need(k==3 and (arb(2).log()/2).cos()>0,"Parity span")
        E[1,0] = E[2,0] = arb(0)
    limits = timing(sites,L,z)
    directions = [1 if L[1,j]>0 else -1 for j in range(len(sites))]
    need(all(v*L[1,j]>0 for j,v in enumerate(directions)),"Noise pattern")
    limits.update(k=k,angular=[n for n,t in sites],height=[up(t) for n,t in sites],
                  direction=directions,lipschitz=[[up(e) for e in r] for r in E.tolist()])
    limits["thresholds"] = {key:radius(limits,key) for key in ("common","independent")}
    limits["base"] = error(limits,0,"common")
    return limits


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {s:digest((HERE/s).read_bytes()) for s in PINS}
    tables = {}
    for key in CASES:
        b = account(key)
        tables[key] = b
        print(key,b["base"],[b["thresholds"][k]["ppb"] for k in ("common","independent")],flush=True)
    save("drift231.json",encoded(dict(inputs=src,units=UNIT,parts=PARTS,tables=tables)),write)


if __name__=="__main__":
    run(mode())
