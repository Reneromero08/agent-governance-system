"""Enclose a spectral parameter conditionally from its six-decimal interval and modularity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh collocate228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

import json
from pathlib import Path
from flint import acb, arb, arb_mat, ctx

HERE = Path(__file__).resolve().parent


def need(ok,why):
    if not ok:
        raise ArithmeticError(why)


def seeds():
    d = json.loads((HERE/"seeds228.json").read_bytes())
    need(tuple(map(int,d))==(11,13,14,16,17),"Seed cohort")
    return list(d.values())


def envelope(z,r):
    # Bound K_{i(r+u)}(z) on |u| <= 1 by shifting the integration contour.
    v = (r/z).atan()
    b = z*v.cos()
    return ((1-r)*v-b+1/(2*b)).exp()*(arb.pi()/(2*b)).sqrt()


def radial(n,y,r,cert):
    z = 2*arb.pi()*n*y
    scale = y.sqrt()
    if z>230:
        v = arb(0,(-z).exp())
    else:
        v = scale*acb(z).bessel_k(acb(0,r)).real
    if not cert:
        return (v,)
    w = scale*envelope(z,r)
    if z>96:
        derivative = arb(0,w)
    else:
        h = arb(2)**-106
        derivative = scale*acb(z).bessel_k(acb(-h,r)).imag/h+arb(0,w*h*h/(1-h*h))
    return v,derivative,w


def matrix(r,size,y,offset,cert):
    # At 0<x<1/2 and 1/2<=y<=3/4 the inverted height is larger.
    common = [radial(k,y,r,cert) for k in range(1,size+1)]
    rows = [[] for _ in range(3 if cert else 1)]
    for i in range(size):
        x = (i+offset)/(2*size)
        den = x*x+y*y
        u,h = -x/den,y/den
        need(den<1,"Wrong reflection side")
        for target in rows:
            target.append([])
        for n,a in enumerate(common,1):
            b = radial(n,h,r,cert)
            s,t = (2*n*x).sin_pi(),(2*n*u).sin_pi()
            rows[0][-1].append(s*a[0]-t*b[0])
            if cert:
                rows[1][-1].append(s*a[1]-t*b[1])
                rows[2][-1].append(abs(s)*a[2]+abs(t)*b[2])
    return tuple(map(arb_mat,rows))


def parts(m):
    n = m.nrows()
    block = arb_mat([[m[i,j] for j in range(1,n)] for i in range(1,n)])
    rhs = arb_mat([[-m[i,0]] for i in range(1,n)])
    return block,rhs


def residual(t,size,y,offset):
    a, = matrix(t,size,y,offset,False)
    block,rhs = parts(a)
    c = block.solve(rhs)
    v = a[0,0]+sum(a[0,j]*c[j-1,0] for j in range(1,size))
    need(v.is_finite(),"Invalid approximation")
    return v.mid()


def center(seed,size,y,offset):
    # Secant iterations supply a convenient center only. The subsequent
    # inclusion argument starts over from the full six-place interval.
    a,b = arb(seed).mid(),(arb(seed)+arb("1e-7")).mid()
    f = residual(a,size,y,offset)
    for _ in range(9):
        g = residual(b,size,y,offset)
        c = (b-g*(b-a)/(g-f)).mid()
        if abs(c-b)<arb("1e-82"):
            return c
        a,b,f = b,c,g
    return b


def column(values):
    return arb_mat([[v] for v in values])


def major(m):
    return arb_mat([[abs(m[i,j]) for j in range(m.ncols())] for i in range(m.nrows())])


def omit(n,y):
    u = (-2*arb.pi()*y).exp()
    return 2*u**n*(n-(n-1)*u)/(1-u)**2


def enclose(seed,size=53,height=(63,100),shift=(1,2)):
    ctx.prec = 768
    ctx.threads = 1
    y,offset = (arb(a)/b for a,b in (height,shift))
    t = center(seed,size,y,offset)
    a,d,w = matrix(t,size,y,offset,True)
    block,rhs = parts(a)
    inv = block.inv()
    rest = block.solve(rhs)
    # Recheck every column of the approximate left null vector against
    # the original interval matrix. No exact nullspace is assumed.
    scale = [(2*arb.pi()*j*y).exp().mid() for j in range(2,size+1)]
    pre = arb_mat([[a[i,j].mid()*scale[j-1] for i in range(1,size)] for j in range(1,size)])
    zrest = -pre.solve(column([a[0,j].mid()*scale[j-1] for j in range(1,size)]))
    z = arb_mat([[arb(1)]+[x.mid() for x in zrest.entries()]])
    bias = sum((1 if j==0 else 2*(j+1))*abs(v) for j,v in enumerate((z*a).entries()))
    slope = z*d
    error = omit(size+1,y)
    bounds = column([1]+[2*n for n in range(2,size+1)])
    second = w*bounds
    first = major(d)*bounds
    absolute = major(inv)
    radius = (abs(t-arb(seed))+arb("5e-7")).upper()
    need(radius<arb("1.1e-6"),"Secant left the neighborhood")
    for step in range(14):
        # Re-enclose the coefficients via the first order expansion.
        rem = [error+radius**2*x/(1-radius) for x in second.entries()]
        rhs_err = column([rem[i]+radius*first[i,0] for i in range(1,size)])
        rads = absolute*rhs_err
        coeff = [arb(1)]
        for j in range(size-1):
            value = rest[j,0]+arb(0,rads[j,0])
            cap = arb(0,2*(j+2))
            need(value.overlaps(cap),"Disjoint growth constraint")
            coeff.append(value.intersection(cap))
        denominator = abs((slope*column(coeff))[0,0])
        need(denominator>0,"Derivative unresolved")
        drift = (major(z)*column(rem))[0,0]
        bound = ((bias+drift)/denominator).upper()
        if bound>=radius or bound>radius*arb("0.999999"):
            break
        radius = bound
    need(abs(t-arb(seed))<arb("5e-7")+radius,"Inconsistent seed")
    return t,radius,coeff


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",required=True)
    parser.parse_args()
    for i,s in enumerate(seeds()):
        t,r,c = enclose(s)
        print(i,r.str(5),flush=True)
        need(r<arb("1e-65"),"Need more precision")
