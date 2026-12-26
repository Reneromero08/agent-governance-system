"""Challenge the frozen policies, including controls at arbitrarily small mass.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from acquire import (ROOT, R, HALF, SCALE, Q, rotate, check, receipt, json, PI,
                     lru_cache, cycle, characters, count, ball)
from solve import load, mask, problem, recover
from observer import UNIT, LN2, read


@lru_cache(None)
def coefficients(d,k):
    fs = cycle(d)
    return characters(fs,[count(f,k) for f in fs])


@lru_cache(None)
def kernel(d,j,k):
    s = j+HALF
    x = 2*PI*k/R(d).sqrt()
    error = (s*x.log()-s.lgamma()).exp()*(1/s+1/(s-1))
    return 1+ball(error)


def mode(d,k,v,j,side):
    if j == 3:
        # The original grid has both spatial and completed heat calculations.
        z = R(v[0],1)/SCALE
    else:
        check(j >= 20, "short expansion")
        N = 16
        z = R(0)
        for n in range(1,N+1):
            coefficient = coefficients(d,n)[k-1]
            z += coefficient*R(n)**(-HALF-j)*(1 if side=="R" else kernel(d,j,n))
        z += ball((1 if side=="R" else 2)*R(N)**(2-j)/(j-2))
    return z if side == "R" else z*R(d)**j


def ask(signal,j,side):
    check(side in ("R","W"), "side")
    z = sum(w*mode(d,k,v,j,side) for w,d,k,v in signal)
    log = UNIT*z.log()/LN2
    code = int((log.mid()+HALF).floor().unique_fmpz())
    check(abs(log-code) <= 1, "unresolved bits")
    return code


def price(call):
    j,side,bits = call
    corrected = R(bits,1)/UNIT
    if side == "R":
        return abs(corrected)
    return abs(corrected+(2*(HALF+j).lgamma()-PI.log()-j*(4*PI**2).log())/LN2)


def controls(inside,outside):
    def sample(signal,index):
        return sum(w*R(v[index],1)/SCALE*(rotate(d,Q(15,4)) if index==8 else 1)
                   for w,d,k,v in signal)
    out = {}
    for index,label in ((10,"a5"),(8,"critical")):
        a,b = [sample(src,index) for src in (inside,outside)]
        def encode(v):
            return [float(v.real),float(v.imag)]
        # Additive 40-bit boxes for the signed controls.
        gap = max(abs((a-b).real),abs((a-b).imag))
        out[label] = dict(inside=encode(a),outside=encode(b),gap=float(gap),
                          separated=bool(gap > R(2)/UNIT))
    return out


def audit(case,panel):
    t,name,ids = case["t"],case["name"],case["basis"]
    masked = mask(panel,name)
    cols,rhs,_ = problem(masked,name)
    weights,_ = recover(cols,rhs,ids)
    rows = {f["d"]:f["values"] for f in panel}
    inside,outside,tiny = [],[],[]
    e = R(2)**-384
    for i,w in zip(ids,weights):
        d,k,_ = masked[i]
        v = rows[d][k-1]
        if d == t:
            inside.append((w,d,k,v))
            tiny.append((w*(1-e),d,k,v))
        else:
            outside.append((w/2,d,k,v))
            if d < t:
                tiny.append((w*e,d,k,v))
    verdicts = {}
    for kind,signal in zip(("one","two","tiny"),(inside,outside,tiny)):
        check(0 in sum(x[0] for x in signal)-1,"mass")
        verdicts[kind] = {}
        for policy in ("four","five","bounded"):
            r = read(lambda j,s: ask(signal,j,s),policy,180000 if policy=="bounded" else None)
            if kind != "two":
                check(r["state"]=="unresolved","false rejection")
            calls = r["calls"]
            r.update(max_raw_log2=float(max(map(price,calls))),
                     max_corrected_log2=max(abs(c[2])/UNIT for c in calls),
                     max_j=max(c[0] for c in calls))
            verdicts[kind][policy] = r
    control = controls(inside,outside)
    print(t,name,[(p,x["state"],len(x["calls"]),x["max_j"]) for p,x in verdicts["two"].items()],
          [v["gap"] for v in control.values()],flush=True)
    return dict(t=t,name=name,controls=control,verdicts=verdicts)


if __name__ == "__main__":
    panels = {p[0]["d"]:p for p in load()}
    cases = json.loads((ROOT/"cases.json").read_text())
    receipt("challenge.json",[audit(c,panels[c["t"]]) for c in cases if c["verdict"]=="certified"])
