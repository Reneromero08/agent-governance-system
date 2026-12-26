"""Two infinite evaluations of each mode on the frozen grid.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import json
import sys
from flint import acb as C, arb as R, ctx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"line"))
from design import prime, cycle, check, eigen, count
from spatial import box, chowla, rotate, HALF, PI, ball, characters

ctx.prec = 448
ctx.threads = 1
SCALE = 2**106
SITES = [(7, 0), (13, 0), (2, 0), (3, 2)]
TIMES = [0, Q(5,4), Q(5,2), Q(15,4)]


def receipt(filename, info):
    text = json.dumps(info, indent=2, sort_keys=True, allow_nan=False)+"\n"
    path = ROOT/filename
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(text)
    else:
        check(sys.argv[1:] == ["--check"] and path.read_text() == text, filename)


def panels():
    good = []
    for t in range(48007,180001,24):
        ds = (t,t-24,t+24)
        if all(prime(d) for d in ds):
            try:
                for d in ds:
                    cycle(d)
            except ArithmeticError:
                continue
            good.append(ds)
    check(len(good) == 41 and good[0][0] == 48823 and good[-1][0] == 179143, "panel")
    return [good[0],good[-1]]


def point(key):
    return C(R(key[0])/(4 if key[1] else 2), key[1])


@lru_cache(None)
def fourier_constant(key):
    s = point(key)
    first = (2*s).zeta()
    second = (PI.sqrt()*(s-HALF).gamma()*(2*s-1).zeta()/s.gamma()
              if key != (2,0) else None)
    return first, second, 4*C(PI)**s/s.gamma()


@lru_cache(None)
def divisor(key, k):
    s = point(key)
    return sum(C(R(k)/(j*j))**(s-HALF) for j in range(1,k+1) if k%j == 0)


def fourier(d, form, key):
    a,b,_ = form
    y = R(d).sqrt()/(2*a)
    s = point(key)
    first, second, scale = fourier_constant(key)
    lead = first*C(a)**(-s)
    if second is None:
        # Laurent constant up to a term common to every class.
        lead += PI*R(a).log()/R(d).sqrt()
    else:
        lead += second*C(y)**(1-2*s)*C(a)**(-s)
    total = C(0)
    for k in range(1,32):
        x = 2*PI*y*k
        if x > 135:
            tail = ball(4*k**7*(-x).exp())
            total += C(tail,tail)
            break
        total += divisor(key,k)*(PI*k*b/a).cos()*C(x).bessel_k(s-HALF)
    else:
        raise ValueError("Bessel tail")
    return lead+scale*C(a)**(-s)*C(y)**(HALF-s)*total


def integral(d, boxes, cutoff, s):
    # Evaluate the completed split integral in reverse order at 1-s.
    # Dropping the common pole contribution is legal after the character sum.
    alpha = 2*PI/R(d).sqrt()
    table = {}
    for k in sorted(set().union(*boxes)):
        x = C(alpha*k)
        v = x**(s-1)*x.gamma_upper(1-s)
        if s.real == HALF:
            table[k] = 2*v.real
        else:
            table[k] = v+x**(-s)*x.gamma_upper(s)
    tail = ball(4*(-(cutoff+1)*alpha).exp()/(alpha*(1-(-alpha).exp())))
    # Both completed values coincide. Convert to ordinary right units.
    factor = C(alpha)**s/s.gamma()
    return [(sum(table[j]*n for j,n in row.items())+C(tail,tail))*factor for row in boxes]


def encode(v):
    n = int((v.mid()*SCALE+HALF).floor().unique_fmpz())
    check(abs(v*SCALE-n) <= 1, ("precision",v))
    return n


def bank(d):
    fs = cycle(d)
    cutoff = int((111*R(d).sqrt()/(2*PI)).floor().unique_fmpz())+1
    boxes = [box(f, cutoff) for f in fs]
    values, bounds = [], []
    def add(a, b, complex_site=False):
        delta = [x-y for x,y in zip(a,b)]
        err = max(float(abs(v).upper()) for v in delta)
        check(all(0 in v for v in delta) and err < 1.e-27, (d,len(values),err,delta[0]))
        bounds.append(err)
        values.append([encode(x.real) for x in a])
        if complex_site:
            values.append([encode(x.imag) for x in a])
        else:
            check(all(0 in x.imag for x in a), "real site")
    for key in SITES:
        z = characters(fs,[fourier(d,f,key) for f in fs])
        other = characters(fs,integral(d,boxes,cutoff,point(key)))
        add(z,other,key[1]!=0)
    for t in TIMES:
        s = C(HALF,R(t.numerator)/t.denominator)
        hardy = characters(fs,[chowla(d,f,t) for f in fs])
        raw = characters(fs,integral(d,boxes,cutoff,s))
        add(hardy,[a/rotate(d,t) for a in raw])
    for p in (2,5):
        row = [counts.get(p,0) for counts in boxes]
        check(row == [count(f,p) for f in fs], "prime coefficient")
        values.append([encode(R(x)) for x in characters(fs,row)])
    print(d, len(fs)-1, cutoff, max(bounds), flush=True)
    return dict(d=d, heat_cutoff=cutoff, errors=bounds, values=list(map(list,zip(*values))))


if __name__ == "__main__":
    data = [[bank(d) for d in ds] for ds in panels()]
    receipt("values.json",dict(scale=SCALE, grid=["R3","R6","L1","interior_real",
            "interior_imag","center","H1.25","H2.5","H3.75","a2","a5"], panels=data))
