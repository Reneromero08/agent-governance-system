"""Measure all five harmonic contributions on a finer grid after the correction budgets are frozen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fold214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np

from band214 import check, committed, finish, options, pins, require
from budget214 import pair
from sparse214 import BoundedContour, HEIGHT, LAST, S, normal, profile

SHIFTS = np.arange(-2,3)
SRC = ("fold214.py","FOLD214.md","budget214.py","sparse214.py","forecast198.py",
       "../spectral_60_70/accurate_wave.py","budget.json","queue.json","sparse.json")


def measure(v,contour):
    r = v["r"]
    h = v["grids"]["adaptive"]["h"]
    u = np.arange(int(5*HEIGHT/h)+1)*(h/5)
    require(len(u[::5])==v["grids"]["adaptive"]["n"] and u[-1]<=HEIGHT<u[-1]+h/5,
            "Finite grids are not nested")
    b = profile(v["fit"]["weights"],r,u,contour)
    z = S[[0,-1]]
    freqs = z[:,None]+1j*v["omega"]*SHIFTS[None,:]
    m = (2*np.sinh(np.multiply.outer(freqs-.5,u)))@b
    coarse = (2*np.sinh(np.outer(z-.5,u[::5])))@b[::5]
    factor = np.exp(normal(z[1],r)-normal(z[0],r))
    a,t = m[0]/m[0,2],factor*m[1]/m[0,2]
    raw = complex(*v["forecasts"]["raw"][-1])
    base = sum(a[j] for j in (0,1,3,4))
    rest = sum(t[j] for j in (0,3,4))
    folded = t[1]
    # raw = fine + first negative shift + other shifts - base change * raw
    closed = t[2]+folded+rest-base*raw
    residual = abs(closed/raw-1)
    term = complex(*v["terms"]["primary"])
    require(np.isfinite([*a,*t,raw,residual]).all(),"Nonfinite diagnostic")
    return dict(packet=v["packet"],n=len(u),entries=len(u)*LAST,
                raw=pair(raw),fine=pair(t[2]),fold=pair(folded),base=pair(base),rest=pair(rest),
                denom=list(map(pair,a)),numer=list(map(pair,t)),closure=float(residual),
                filter_error=list(map(float,abs(m.sum(axis=1)/(5*coarse)-1))),
                discrepancy=float(abs(term/folded-1)),relative_size=float(abs(folded/raw)),
                phase_difference=float(np.angle(term/folded)))


def run(args):
    committed("budget")
    src = pins(*SRC)
    rows = list(check("sparse.json")["rows"])
    q = check("queue.json")
    if q["addition"]:
        require(rows[q["packet"]]["abstained"],"Replacement")
        rows[q["packet"]] = q["addition"]["sparse"]
    contour = BoundedContour.build(1.50,1216)
    measurements = {}
    for j,v in enumerate(rows if args.write else rows[::-1],1):
        if not v["abstained"]:
            measurements[v["packet"]] = measure(v,contour)
        if j%5==0:
            print("Fine grids",j,flush=True)
    values = [measurements[i] for i in sorted(measurements)]
    report = {k:max(x[k] for x in values) for k in ("closure","discrepancy","relative_size")}
    print("Maxima",report)
    finish("fold.json",src,args.write,rows=values,maximum=report,
           scope="Extra h/5 calculation on the same fit, only after all budget decisions. No comparison targets.")


if __name__=="__main__":
    run(options(__doc__))
