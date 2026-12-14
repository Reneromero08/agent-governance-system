"""Enclose the projected sensitivities of each Gaussian prime and the unobserved infinite tail.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh budget229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from math import isqrt
from flint import arb,acb,arb_mat,ctx
from angular229 import DESIGNS,FIT,STEPS
from peel227 import HERE,digest,encoded,mode,need,save

H = 64
UNIT = 10**12
BINS = 128


def up(x):
    return int((x.upper()*UNIT).ceil().unique_fmpz())


def prime(n):
    return n>1 and all(n%d for d in range(2,isqrt(n)+1))


def representatives(h):
    points = [(1,1)]
    for a in range(2,h+1):
        if a%4==3 and prime(a):
            points.append((a,0))
        for b in range(1,a):
            if prime(a*a+b*b):
                points.extend(((a,b),(a,-b)))
    need(tuple(points[:6])==FIT,"Gaussian factors")
    return points


def column(p,sites):
    q = acb(*p)
    u = abs(q)
    w = (q.conjugate()/u)**12/u**6
    step = -arb.pi()*u.log()/(30*arb(5).log())
    return [w*acb(0,j*step).exp() for j in sites]


def basis(sites,k):
    z = [column(p,sites) for p in FIT[:k]]
    M = arb_mat([[arb(1)]+[v[j].real for v in z] for j in range(len(sites))])
    A = M.transpose()
    B = (A*M).inv()*A
    L = arb_mat([[B[i,j] for j in range(len(sites))] for i in range(1,k+1)])
    return L,z


def derivative(L,z,bins):
    # Each column has a single real coefficient shared across every site.
    # Take the absolute value AFTER applying the left inverse.
    k = len(z)
    E = arb_mat(k,k)
    for h,values in enumerate(z):
        slopes = []
        for a in range(bins):
            x = arb(arb(4*a+2)/bins-2,arb(2)/bins)
            slopes.append([((q/(1-x*q+q*q))-q).real for q in values])
        intervals = L*arb_mat(slopes).transpose()
        for i in range(k):
            E[i,h] = max(abs(intervals[i,v]).upper() for v in range(bins))
    return E


def tail(L,sites,k):
    modes = representatives(H)[k:]
    U = arb_mat([[v.real for v in column(p,sites)] for p in modes])
    projected = L*U.transpose()
    # First harmonics and higher powers through the square of side H.
    local = [2*sum(abs(projected[i,j]) for j in range(len(modes))) for i in range(k)]
    high = arb(0)
    for a,b in modes:
        r = arb(1)/(a*a+b*b)**3
        high += r*r/(1-r)
    # 2m Gaussian integers modulo units in shell m, each term <= 2m^-6/(1-m^-6).
    beyond = 1/(arb(H)**4*(1-arb(H+1)**-6))
    return local,high+beyond,len(modes)


def certify(key):
    sites,k = DESIGNS[key]
    L,z = basis(sites,k)
    E = derivative(L,z,BINS)
    if key in ("seven","eight"):
        local,higher,count = tail(L,sites,k)
    else:
        local,higher,count = [arb(0)]*k,arb(0),0
    gain = [sum(abs(L[i,j]) for j in range(len(sites))) for i in range(k)]
    noise = [n/99999 for n in gain]
    base = [x+n+higher*g for x,n,g in zip(local,noise,gain,strict=True)]
    v = [arb(2)]*k
    history = []
    for _ in range(STEPS):
        effect = (E*arb_mat([[x] for x in v])).entries()
        v = [min(arb(4),(b+e).upper()) for b,e in zip(base,effect,strict=True)]
        history.append(list(map(up,v)))
    signs = [1 if L[1,j]>0 else -1 for j in range(len(sites))]
    need(all(b*L[1,j]>0 for j,b in enumerate(signs)),"Uncertain direction")
    return dict(sites=sites,k=k,omitted=count,direction=signs,
                noise=list(map(up,noise)),fundamentals=list(map(up,local)),
                powers_and_far=[up(higher*g) for g in gain],
                lipschitz=[[up(E[i,j]) for j in range(k)] for i in range(k)],
                history=history,peak=max(history[-1][:3]))


def run(write):
    ctx.threads = 1
    ctx.prec = 160
    rows = {key:certify(key) for key in DESIGNS}
    for k,row in rows.items():
        print(k,row["history"][-1],"peak",row["peak"],flush=True)
    src = {n:digest((HERE/n).read_bytes()) for n in ("budget229.py","angular229.py")}
    save("budget229.json",encoded(dict(inputs=src,unit="1e-12",cases=rows)),write)


if __name__=="__main__":
    run(mode())
