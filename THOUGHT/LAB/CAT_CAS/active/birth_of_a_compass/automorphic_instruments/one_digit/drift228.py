"""Test whether unrefined spectral values satisfy independent necessary modular conditions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh drift228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

import json
from flint import arb, arb_mat, ctx
from collocate228 import matrix, omit, parts, residual, column, seeds
from peel227 import HERE, digest, encoded, mode, need, save


def test_start(s):
    size,y,offset = 18,arb(7)/10,arb(2)/5
    m, = matrix(s,size,y,offset,False)
    v,_ = parts(m)
    factor = [(2*arb.pi()*k*y).exp().mid() for k in range(2,size+1)]
    pre = arb_mat([[v[i,j].mid()*factor[j] for i in range(size-1)] for j in range(size-1)])
    z = (-pre.solve(column([m[0,j+1].mid()*factor[j] for j in range(size-1)]))).entries()
    left = arb_mat([[arb(1)]+[a.mid() for a in z]])
    vals = (left*m).entries()
    cost = sum(2*(j+1)*abs(q) for j,q in enumerate(vals) if j)
    cost += sum(abs(a) for a in left.entries())*omit(size+1,y)
    ratio = abs(vals[0])/cost
    need(ratio>1,"Point value not excluded")
    # Follow up with a point estimate only. This does not replace the interval solve.
    a,b = s,(s+arb("3e-7")).mid()
    f = residual(a,size,y,offset)
    for _ in range(4):
        g = residual(b,size,y,offset)
        a,b,f = b,(b-g*(b-a)/(g-f)).mid(),g
    return ratio,b


def run(write):
    ctx.prec = 416
    ctx.threads = 1
    src = {f:digest((HERE/f).read_bytes()) for f in ("drift228.py","collocate228.py",
            "seeds228.json",*("center228_"+str(j)+".txt" for j in range(5)))}
    rows = []
    for j,seed in enumerate(seeds()):
        truth = arb((HERE/("center228_"+str(j)+".txt")).read_text().strip())
        result = {}
        for k in ("seed","-1e-5","-1e-7","1e-7","1e-5"):
            s = (arb(seed) if k=="seed" else truth+arb(k)).mid()
            ratio,fit = test_start(s)
            err = abs(fit-truth)+arb("1e-65")
            need(err<arb("1e-12"),"Poor recentering")
            result[k] = dict(exclusion_factor=int(ratio.lower().floor().unique_fmpz()),
                             recentered_units_1e20=int((err.upper()*10**20).ceil().unique_fmpz()))
        rows.append(result)
        print(j,min(x["exclusion_factor"] for x in result.values()),
              max(x["recentered_units_1e20"] for x in result.values()),flush=True)
    save("drift228.json",encoded(dict(inputs=src,rows=rows)),write)


if __name__=="__main__":
    run(mode())
