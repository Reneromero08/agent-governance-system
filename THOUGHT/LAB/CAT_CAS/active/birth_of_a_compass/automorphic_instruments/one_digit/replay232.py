"""Test endpoints by direct local factors and replay the nonlinear decoder with harmonic polynomials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json

from flint import arb,acb,ctx
from height231 import U,above,below
from budget229 import representatives
from peel227 import HERE,mode,save,need,encoded,digest

S = 10**12


def f(x,r,u):
    return (1-r*r)**2+(x*r)**2+4*(u*r)**2-2*(1+r*r)*x*r*u


def collision(d):
    # Reconstruct the log half gap at the lower and upper budget
    # endpoints by direct rational local factors, without series expansion.
    p = [(a,b) for a,b in representatives(36) if b>0 and a>b]
    angles = [acb(a,b).arg()*4 for a,b in p]
    rho = [arb(a*a+b*b) for a,b in p]
    out = []
    for t in sorted({d["height"],d["through"]}):
        data = [(ang,arb(w)/S,r**-3,r.log()*t/(2*10**6))
                for ang,w,r in zip(angles,d["weights"],rho,strict=True)]
        profile = []
        for m in range(1,d["cap"]+1):
            total = arb(0)
            for angle,x,r,phase in data:
                v = (angle*m-phase).cos()
                u = (angle*m+phase).cos()
                total += ((f(-x,r,v)*f(x,r,u))/(f(x,r,v)*f(-x,r,u))).log()/4
            # Minimum error relative to the reported value is attained
            # at the arithmetic mean of the two true magnitudes.
            profile.append(abs(total).tanh())
        prior = max(x.upper() for x in profile[:d["hidden"]])
        need(prior<arb(1)/100000,"Endpoint failure")
        out.append(dict(height=t,before=above(prior),edge=below(profile[-1]),
                        values=list(map(above,profile))))
    if d["cap"]==d["hidden"]+1:
        need(out[0]["edge"]>U//100000,"Missing change at the new channel")
    return out


def prepare(d):
    t = arb(d["height"])/10**6
    points = dict(d["row"])
    m = sorted(set(points)|{-i for i in points})
    q = [arb(points.get(i,0))/S for i in m]
    r = arb(1)/125
    phi = [t*arb(5).log()/2+4*i*(arb(1)/2).atan() for i in m]
    def coefficients(row):
        return [r**k*sum(a*(k*b).cos() for a,b in zip(row,phi,strict=True))/k
                for k in range(2,17)]
    coeff = coefficients(q),coefficients(q[::-1])
    high = sum(map(abs,q))*4*r**17/(17*(1-r))
    return (q,coeff,arb(0,high),[x.cos() for x in phi],
            (t*arb(2).log()/2).cos(),[m.index(i) for i in d["pair"]])


def series(x,params):
    p,s = arb(2),x
    v = arb(0)
    for c in params:
        p,s = s,x*s-p
        v += s*c
    return v


def audit(ops,values,kind,guess):
    q,(a,b),err,cos,u,(i,j) = ops
    delta = {"clean":0,"a+":95,"a-":-95,"b+":95,"b-":-95,"reverse":0}[kind]
    mask = q[::-1] if kind.startswith("b") else q
    vals = values[::-1] if kind=="reverse" else values
    h = [arb(v)/10**14-(1+arb(delta if w>0 else -delta if w<0 else 0)/10**7).log()
         for v,w in zip(vals,mask,strict=True)]
    raw = [sum(x*y for x,y in zip(t,h,strict=True)) for t in (q,q[::-1])]
    def clipped(x):
        return (abs(x+2)-abs(x-2))/2
    x = y = arb(0)
    for _ in range(12):
        x,y = (clipped(raw[0]-series(x,a)-series(y,b)+err),
               clipped(raw[1]-series(y,a)-series(x,b)+err))
    need(abs(x*S-guess[1])<1 and abs(y*S-guess[2])<1,"Series discrepancy")
    def adjusted(k):
        r = arb(1)/125
        return h[k]+(f(x,r,cos[k])*f(y,r,cos[-k-1])).log()/2
    def contrast(w):
        r = arb(1)/8
        return (f(w,r,-u)/f(w,r,u)).log()/4
    d = (adjusted(i)-adjusted(j))/2
    l,r = arb(guess[0]-1)/S,arb(guess[0]+1)/S
    need(-2*S<=guess[0]<=2*S and (l< -2 or contrast(l)<d) and (r>2 or d<contrast(r)),
         "Ramified inverse")


def run(write):
    ctx.prec,ctx.threads = 256,1
    src = {k:digest((HERE/k).read_bytes()) for k in
           ("replay232.py","search232.json","bound232.json","panel232.json","blind232.json",
            "grade232.json","budget229.py","height231.py","peel227.py")}
    d,bd,p,b,g = [json.loads((HERE/(k+"232.json")).read_bytes())
                  for k in ("search","bound","panel","blind","grade")]
    signals = dict(fresh=p["fresh"],primary=[x for x,y in p["pairs"]],
                   conjugate=[y for x,y in p["pairs"]])
    results = {}
    for v,w in zip(d["rows"],bd["rows"],strict=True):
        key = str(v["cap"])
        details = collision(v)
        need(all(a["before"]<=w["lower"]["relative"] for a in details),"Envelope")
        n = 0
        if key in p["index"]:
            indices = p["index"][key]
            ops = prepare(v)
            need(len(indices)==len(ops[0])==w["upper"]["readings"],"Sites")
            for name,rows in signals.items():
                trials = b["predictions"][key][name]
                for row,sets,ref in zip(rows,trials,g["refs"][name],strict=True):
                    for kind,guess in zip(b["variants"],sets,strict=True):
                        audit(ops,[row[i] for i in indices],kind,guess)
                        truth = [ref[0],ref[2],ref[1]] if kind=="reverse" else ref
                        for a,(lo,hi) in zip(guess,truth,strict=True):
                            need(max(abs(a-lo),abs(a-hi))*100<=3*S,"Reference")
                            n += 1
        print(key,details[0]["before"]/1e12,details[0]["edge"]/1e12,n,flush=True)
        results[key] = dict(checks=n,profiles=details)
    need(sum(r["checks"] for r in results.values())==4320,"Count")
    save("replay232.json",encoded(dict(unit=U,inputs=src,results=results)),write)


if __name__=="__main__":
    run(mode())
