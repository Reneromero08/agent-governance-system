"""Audit the log readout using interval cosine sums and a separate prime-power expansion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import comb
import json
from flint import arb, arb_mat, ctx

from peel227 import HERE, P, PACKETS, ARMS, SCALE, digest, encoded, mode, need, save

MASS = 10**12
LIMITS = (180,80,50,40)
EPS = 100  # picounits allocated to the numeric observer


def up(x):
    return int((x.upper()*MASS).ceil().unique_fmpz())


def power(p):
    return arb(p)**(arb(7)/5)


def weights(m):
    # Count the lower half of the sixfold convolution, then fold it.
    size = 132*m
    center = 3*(size-1)
    nums = []
    for k in range(center,-1,-1):
        n = sum((-1)**j*comb(6,j)*comb(k-size*j+5,5) for j in range(3) if k>=j*size)
        nums.append(n if k==center else 2*n)
    need(sum(nums)==size**6 and min(nums)>0,"Invalid filter mass")
    return [arb(x)/size**6 for x in nums]


def projection(m):
    w = weights(m)
    n = len(w)
    cols = [[arb(int(x))/SCALE for x in (HERE/name).read_text().splitlines()[:n]]
            for name in PACKETS]
    if m==80:
        e = arb(9999)/10**9
        theta = 2*arb(127).log()/132
        cs = [(theta*j).cos_pi() for j in range(n)]
        need(all(abs(x)>0 for x in cs),"Unclear perturbation")
        for b in (e,-e):
            plus,minus = -(1+b).log(),-(1-b).log()
            cols.append([plus if x>0 else minus for x in cs])
    readings = arb_mat(cols).transpose()
    coeff,noise = {},{}
    for p in P:
        theta = 2*arb(p).log()/132
        row = [x*(theta*j).cos_pi() for j,x in enumerate(w)]
        noise[p] = sum(map(abs,row))
        v = arb_mat([row])*readings
        coeff[p] = [2*power(p)*v[0,j] for j in range(len(cols))]
    return coeff,noise


def response(d,m):
    return ((m*d).sin_pi()/((132*m)*(d/132).sin_pi()))**6


def projected(m):
    refs = []
    for q,stop in zip(P[:4],LIMITS,strict=True):
        for k in range(2,stop+1):
            refs.append((q,k))
    def entry(p,q,k):
        a,b = arb(p).log(),k*arb(q).log()
        return power(p)*(response(b-a,m)+response(b+a,m))
    return refs,arb_mat([[entry(p,q,k) for q,k in refs] for p in P[4:]])


def series(raw):
    result = []
    tail = arb(0)
    for q,stop in zip(P[:4],LIMITS,strict=True):
        u,x = 1/power(q),raw[q]
        need(abs(x)<arb(5)/2,"Unbounded harmonic")
        a,b = arb(2),x*u
        for k in range(2,stop+1):
            a,b = b,x*u*b-u*u*a
            result.append(b/k)
        tail += 2*(2*u)**(stop+1)/((stop+1)*(1-2*u))
    need(2*power(163)*tail<arb("1e-15"),"Tail budget")
    return result,tail


def audit(rows,m):
    projected_raw,noise = projection(m)
    refs,h = projected(m)
    worst = arb(0)
    labels = (("clean",None),("plus",7),("minus",8)) if m==80 else (("prefix",None),)
    for label,col in labels:
        for i,name in enumerate(PACKETS):
            raw = {p:v[i] if col is None else v[i]+v[col] for p,v in projected_raw.items()}
            y,tail = series(raw)
            shift = h*arb_mat([y]).transpose()
            for j,p in enumerate(P):
                out = [raw[p]]*4
                if j>=4:
                    for k,pair in enumerate(((2,7),(5,3)),1):
                        at = refs.index(pair)
                        out[k] -= h[j-4,at]*y[at]
                    out[3] -= shift[j-4,0]+arb(0,2*power(p)*tail)
                for key,a in zip(ARMS,out,strict=True):
                    err = abs(a-arb(rows[name][label][key][j])).upper()
                    worst = max(worst,err)
    need(up(worst)<=EPS,"Readout error "+worst.str(6))
    print("width",m,"readout discrepancy",worst.str(5),flush=True)
    return up(worst),noise


def inventory():
    for q in range(2,327):
        if any(q%j==0 for j in range(2,q)):
            continue
        n,k = q,1
        while n<=326:
            yield n,q,k
            n,k = n*q,k+1


def budgets(m,W,b):
    # Both the true and the subtracted harmonics obey the relaxed n^-5/4 envelope.
    residual = arb(32)/2**42+arb(48)/m**6
    raw,full = {},{}
    for p in P:
        base = power(p)*(2*b*W[p]+residual)
        x,y = base,base
        for n,q,k in inventory():
            if n>2*p or n==p:
                continue
            a = power(p)*response((arb(n)/p).log(),m)
            charge = 2/(k*arb(n)**(arb(9)/7))
            x += a*charge
            if p>7 and q<=7 and k>=2:
                charge = k*arb(q)**(arb(k-1)/7)*raw[q]/power(n)
            y += a*charge
        raw[p],full[p] = x,y
        if p<=7:
            u,v = arb(p)**(arb(7)/64),arb(p)**(arb(1)/7)
            need(u+1/u+x<v+1/v, "Low estimate outside root envelope")
    return dict(raw=[up(raw[p]) for p in P],full=[up(full[p]) for p in P])


def run(write):
    ctx.prec = 192
    ctx.threads = 1
    files = ("audit227.py","peel227.py","peel227.json","shared_log.py",*PACKETS)
    sources = {n:digest((HERE/n).read_bytes()) for n in files}
    pred = json.loads((HERE/"peel227.json").read_bytes())
    need(pred["primes"]==list(P),"Row order")
    out = {}
    for m in (80,20):
        err,w = audit(pred["rows"],m)
        unit = arb(1)/10**12
        out[m] = dict(readout=err,cosine_mass=[up(w[p]) for p in P],
                      clean=budgets(m,w,unit),noisy=budgets(m,w,arb(1)/99999))
        for k in ("clean","noisy"):
            print(m,k,[(max(v)/MASS,P[v.index(max(v))]) for v in out[m][k].values()])
    save("audit227.json",encoded(dict(inputs=sources,unit="1e-12",allowance=EPS,primes=P,
                                      budgets=out)),write)


if __name__=="__main__":
    run(mode())
