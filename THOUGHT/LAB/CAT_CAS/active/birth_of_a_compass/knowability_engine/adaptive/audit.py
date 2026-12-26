"""Rebuild the equalities directly in untransformed site coordinates.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from acquire import ROOT, R, C, HALF, PI, Q, json, check, receipt, SCALE
from solve import load, mask, problem, run, inverse
from acquire import cycle, count, characters
from panel import catos, derivative, invert


def direct(field, k, t, name):
    d = field["d"]
    y = [R(v,1)/SCALE for v in field["values"][k-1]]
    z = R(d)/t
    points = [y[0],y[0]*z**3,y[1],y[1]*z**6]
    if name != "small":
        c = C(y[3],y[4])
        left = c*(C(R(d),0).log()*C(R(1)/4,2)).exp()
        points.extend([y[5],c.real,c.imag,left.real,left.imag])
        for j in range(1,3 if name=="extended" else 2):
            s = C(HALF,R(j)*5/4)
            turn = s.gamma()*((s-HALF)*(R(d).log()/2-(2*PI).log())).exp()
            f = y[5+j]*abs(turn)/turn
            points.extend([f.real,f.imag])
    if name == "extended":
        points.extend([y[2],y[9]])
    # Normalize all three groups separately. Use the true half mass on
    # each outer field directly instead of rescaling its columns.
    return [R(int(d==p)) for p in (t,t-24,t+24)]+[v if d==t else -v for v in points]


def independent(case,fields):
    columns = [direct(fields[d],k,case["t"],case["name"]) for d,k in case["labels"]]
    n = len(columns)
    unit = 2**94
    def rnd(x):
        v = int((x.mid()*unit+HALF).floor().unique_fmpz())
        check(abs(x*unit-v)<2, "94-bit envelope")
        return v
    a = [list(map(rnd,r)) for r in zip(*columns)]
    check(n == len(a), "square")
    b = inverse(a)
    eta = 2*n*max(sum(map(abs,r)) for r in b)
    check(eta<1,"unstable")
    x = [(r[0]+(r[1]+r[2])/2)*unit for r in b]
    e = eta*max(map(abs,x))/(1-eta)
    check(e<min(x),"positive physical weights")
    for w,(d,_),v in zip(x,case["labels"],case["amplitudes"]):
        check(abs(float(w)-v/(1 if d==case["t"] else 2))<float(e)+1e-14,"basis")
    return dict(t=case["t"],name=case["name"],error=float(e),minimum=float(min(x)),
                eta=float(eta),physical_weights=list(map(float,x)))


def odd(field,oracle):
    d = field["d"]
    h = 1+2*len(field["values"])
    odd = range(1,16,2)
    values = invert(derivative(oracle,d),odd)
    trivial = []
    for n,c in zip(odd,values):
        # Count all ideals by Dirichlet convolution at odd norms.
        def symbol(k):
            factors = [p for p in (3,5,7,11,13) if k%p==0]
            sign = 1
            for p in factors:
                while k%p == 0:
                    k //= p
                    sign *= 1 if pow(-d,(p-1)//2,p)==1 else -1
            check(k == 1,"factorization")
            return sign
        total = sum(symbol(k) for k in range(1,n+1,2) if n%k == 0)
        trivial.append(total)
        fs = cycle(d)
        modes = characters(fs,[count(f,n) for f in fs])
        check(abs(total+2*sum(modes)-h*c)<R("1e-50"),"CatOS trace")
        if n==5:
            check(all(u in R(v[10],1)/SCALE for u,v in zip(modes,field["values"])), "a5")
    return dict(d=d,trivial=trivial,principal=values)


if __name__ == "__main__":
    panels = load()
    entries = json.loads((ROOT/"cases.json").read_text())
    certified = []
    for case in entries:
        panel = next(p for p in panels if p[0]["d"]==case["t"])
        if case["verdict"]=="excluded":
            cols,rhs,_ = problem(mask(panel,case["name"]),case["name"])
            v = case["witness"]
            check(min(sum(i*j for i,j in zip(c,v)) for c in cols)>=0 and
                  sum(i*j for i,j in zip(rhs,v))<0, "dual")
        if case["verdict"]=="certified":
            certified.append(independent(case,{f["d"]:f for f in panel}))
    print("Direct-site check",[(c["t"],c["name"],c["error"]) for c in certified],flush=True)
    oracle = catos(15)
    checks = [odd(f,oracle) for p in panels for f in p]
    # Remove both held-out inputs at source and rerun every proposal.
    import solve
    for panel in panels:
        for field in panel:
            for row in field["values"]:
                row[8] = row[10] = None
    solve.load = lambda: panels
    check(json.loads(json.dumps(run()))==entries,"withheld drift")
    receipt("audit.json",dict(witnesses=certified,traces=checks,masked=True))
