"""Recover independent local sums from parity of the completed gas.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error read.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer both missing orientations from depleted Picard gas
OFF-FRAME: supplied full-level reflection, coprime products and spectrum
"""
from pathlib import Path
from flint import arb,acb,arb_mat,ctx
import sys,json

S = 10**12


def need(t,reason):
    if not t:
        raise ValueError(reason)


def box(v):
    def lo(t):
        return int((t*S).lower().floor().unique_fmpz())
    return [lo(v),-lo(-v)]


def fit(data,scale,branch):
    p,J = data["p"],data["J"]
    radial = branch==0
    def entry(t):
        v = [arb(a).union(arb(b))/scale for a,b in t["v"]]
        return acb(v[0]) if radial else acb(v[1],branch*v[2])
    G = {(t["j"],t["k"]):entry(t) for t in data["samples"]}
    noise = arb(0,(2*arb(data["tail"][int(not radial)])/scale).upper())
    A,rhs = [],[]
    for k in range(8):
        def defect(j,z):
            return z*G[j,k]-(z*G[j,-k]).conjugate()
        row = [defect(j,z) for j in range(1,J+1)
               for z in ([1] if radial else [1,acb(0,1)])]
        if k:
            A.append([w.real for w in row])
            rhs.append([-defect(0,1).real+noise])
        if not radial:
            A.append([w.imag for w in row])
            rhs.append([-defect(0,1).imag+noise])
    a,b = arb_mat(A),arb_mat(rhs)
    # Apply the transpose of the center design to all interval equations.
    # No objective uses the label or the constant column.
    m = a.mid().transpose()
    square = m*a
    need(not square.det().contains(0),"projected rank")
    sol = square.solve(m*b)
    need(all(v.contains(0) for v in (a*sol-b).entries()),"joint necessary residual")
    d = arb(p).sqrt()
    if radial:
        return dict(norm=p,rows=len(A),rank=J,sums=[box(sol[j,0]*d**(j+1)) for j in range(J)])
    one,two = [acb(sol[2*j,0],sol[2*j+1,0])*d**(j+1) for j in range(2)]
    phase = (acb(2,-1) if p==5 else acb(3,-2))**4/p**2
    def split(z,w):
        return [(z.real/w.real+h*z.imag/w.imag)/2 for h in (1,-1)]
    x,y = split(one,phase)
    xx,yy = split(two-x*y,phase**2)
    return dict(norm=p,rows=len(A),rank=2*J,branch=branch,
                prime=[box(x),box(y)],square=[box(xx),box(yy)],
                determinant=[box(x*x-xx),box(y*y-yy)])


def infer(panel):
    ctx.prec = 224
    return dict(scale=S,rows=[fit(data,panel["scale"],b)
                              for data in panel["masks"] for b in (0,1,-1)])


if __name__=="__main__":
    check = sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"arguments")
    path = Path("panel.json")
    if check:
        from gas import acquire
        need(json.loads(path.read_text())==acquire(),"acquisition")
    out = infer(json.loads(path.read_text()))
    result = Path("prediction.json")
    if check:
        need(out==json.loads(result.read_text()),"prediction")
    else:
        result.write_text(json.dumps(out,indent=1)+"\n")
    print(out)
