"""Synthesize a finite rational support test from the proposed field alone.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: public band, integer kernel, two sums and short prefix.
VERIFICATION INPUTS: none. Never import the supplier, donor bank or truth.
"""
from kernel import (N, B, A, U, R, Q, SHORT, HERE, real, forms, count, pair,
                    combine, factors, pilot, check, DELTA, GAP, BETA,
                    uncorrected, tables, weight, bound, receipt, json,
                    lru_cache)
from math import isqrt


def basis(t):
    # n is a coefficient address. Each row of M is a target class difference.
    fs = forms(t)
    seen = {}
    address = []
    for n in range(1,SHORT+1):
        a = count(fs[0],n)
        col = [Q(a-count(f,n)) for f in fs[1:]]
        for i,p in seen.items():
            if col[i]:
                col = [x-col[i]*y for x,y in zip(col,p)]
        row = next((i for i,x in enumerate(col) if x),None)
        if row is not None:
            seen[row] = [v/col[row] for v in col]
            address.append(n)
        if len(address) == len(fs)-1:
            break
    if not address or len(address)!=len(fs)-1:
        return None
    m = [[Q(count(fs[0],n)-count(f,n)) for n in address] for f in fs[1:]]
    k = len(m)
    aug = [row+[Q(i==j) for j in range(k)] for i,row in enumerate(m)]
    for i in range(k):
        p = next(j for j in range(i,k) if aug[j][i])
        aug[p],aug[i] = aug[i],aug[p]
        aug[i] = [v/aug[i][i] for v in aug[i]]
        for j in range(k):
            if i!=j:
                aug[j] = [x-aug[j][i]*y for x,y in zip(aug[j],aug[i])]
    inv = [row[k:] for row in aug]
    cost = sum(n*sum(map(abs,row)) for n,row in zip(address,inv))
    return fs,m,address,inv,cost


def lattice(f):
    a,b,c = f
    d = 4*a*c-b*b
    for y in range(1+isqrt(4*a*N//d)):
        r = isqrt(4*a*N-d*y*y)
        for x in range(-((r+b*y)//(2*a)) if y else 1,(r-b*y)//(2*a)+1):
            yield a*x*x+b*x*y+c*y*y,1


def sensitivity(t,adjustment):
    hot,cold = factors(t)
    # L1 bounds for worst-case independent additive coefficient errors.
    # A finite subset is also a lower bound on the actual L1 norm.
    q = (-BETA).exp()
    upper = sum(map(abs,hot))*(q/(1-q)+R(3)*N/B)/B
    upper += R(sum(map(abs,cold)))/(B*B)+real(sum(map(abs,adjustment)))
    v = tables()
    lower = sum(abs(hot[0]*weight(v[0],n)+hot[1]*weight(v[1],n))
                for n in range(SHORT+1,4097))
    return Q(lower,B*B),Q(int(upper.upper().ceil().unique_fmpz()))


@lru_cache(None)
def calibrate(t):
    data = basis(t)
    if data is None:
        return None
    fs,m,address,inv,cost = data
    margin = GAP-DELTA*(1+cost)
    if margin<=0:
        return None
    sizes = []
    def acquire(f):
        size = 0
        def source():
            nonlocal size
            for item in lattice(f):
                size += 1
                yield item
        vector = combine(source())
        sizes.append(size)
        return vector
    origin = acquire(fs[0])
    residual = [uncorrected(t,pair(origin,acquire(f))) for f in fs[1:]]
    check(max(map(abs,residual))<DELTA,"invalid heat bound")
    correction = [sum(x*y for x,y in zip(r,residual)) for r in inv]
    check(all(y==sum(x*z for x,z in zip(r,correction))
              for r,y in zip(m,residual)), "exact annihilation")
    paid = sum(n*abs(z) for n,z in zip(address,correction))
    check(paid<=DELTA*cost,"inverse bound")
    lo,hi = sensitivity(t,correction)
    check(0<lo<=hi,"sensitivity")
    return dict(target=t,rank=len(address),addresses=address,correction=list(map(str,correction)),
                norm=str(cost),margin=str(margin),loss=str(paid),rows=sum(sizes),
                residual_max=str(max(map(abs,residual))),norm1=[str(lo),str(hi)])


def read(vector):
    first = pilot(vector[0])
    if len(first)!=1:
        return dict(verdict="excluded" if not first else "abstain",candidates=first)
    t = first[0]
    cal = calibrate(t)
    if not cal:
        return dict(verdict="abstain",candidates=first)
    raw = uncorrected(t,vector)
    s = raw-sum(Q(z)*vector[n+1] for n,z in zip(cal["addresses"],cal["correction"]))
    check(s>=0,"outside support contract")
    noise = {}
    lo,hi = map(Q,cal["norm1"])
    for bits in (80,224):
        if s>hi/2**bits:
            value = "separated"
        elif s<=lo/2**bits:
            value = "overlap"
        else:
            value = "inconclusive"
        noise[str(bits)] = value
    return dict(candidates=first,verdict="one" if s==0 else "outside",
                raw=str(raw),score=str(s),raw_zero=raw==0,raw_reject=raw>DELTA,
                noise=noise,foreign_upper=str(min(Q(1),s/Q(cal["margin"]))))


def run():
    assumptions = bound()
    records = json.loads((HERE/"observed.json").read_text())
    results = {}
    for item in records:
        r = read(tuple(map(Q,item["observed"])))
        results[item["key"]] = r
        print(item["key"],r["candidates"],r["verdict"],float(Q(r.get("score","0"))),
              r.get("noise"),flush=True)
    targets = sorted({t for r in results.values() for t in r["candidates"]})
    receipt("decisions.json",dict(tests=results,calibrations=[calibrate(t) for t in targets],
                                  assumptions=assumptions))


if __name__=="__main__":
    run()
