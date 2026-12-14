"""Enclose the angular-channel height obstruction and four-reading existence margins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh height231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


from flint import ctx,arb
from peel227 import HERE,digest,encoded,need,mode,save

U = 10**18


def above(x):
    return int((x*U).upper().ceil().unique_fmpz())


def below(x):
    return int((x*U).lower().floor().unique_fmpz())


def slope(r,s):
    b = (1-r*r)**2+4*r*r*s*s
    return r*(1+r*r)*s*(b-4*r*r)/(b+4*r*r)**2


def bounds():
    w = arb(5).log()/2
    r = arb(1)/125
    # Two products with exchanged a=c and b=-c, identical at t=0.
    c = arb(300001)/10000000
    lo = arb(25885)/1000000
    q = 2*r*(1+r*r)*c/(1-r*r)**2
    need(0<q<1 and w*lo<arb.pi()/2,"Range")
    diff = 2*(w*lo).sin()*q/(1-q*q)
    report = (diff/2).exp()-1
    need(report<arb(1)/100000 and 2*c>arb(6)/100,"Obstruction")

    hi = arb(25912)/1000000
    delta = hi*w
    s = (2*delta).sin()
    u = (hi*arb(2).log()/2).cos()
    need(0<s<1 and 0<u<1,"Twists")
    # Approximate split-prime phases in the square to 1e-10 radians.
    # For shells m>=2, sum 4*m^(-5)/(1-2^(-6)) via first term + integral.
    lip = 4*(arb(1)/32+arb(1)/64)/(1-arb(2)**-6)
    box = 512
    far = 1/(arb(box)**4*(1-arb(box+1)**-6))
    extra = lip/10**10+far
    need(extra<arb(5)/10**11,"Phase margin")
    E = arb(1)/99999+arb(5)/10**11
    p = slope(r,s)
    d = slope(arb(1)/8,u)
    # Bound the residual on the half difference of the pair means.
    residual = s*(2*r*(1+r*r)+4*r*r)/(1-r)**4
    need(p>0 and d>0 and E/p<arb(3)/100 and (E+residual)/d<arb(3)/100,"Resolution")
    return dict(height_lower=25885,height_upper=25912,scale=10**6,swap_gap=below(2*c),
                swap_bound=above(report),log_span=above(diff),envelope=above(q),
                split_slope=below(p),ramified_slope=below(d),max_phase_price=above(extra),
                far=above(far),noise=above(E),residual=above(residual),split_error=above(E/p),
                ramified_error=above((E+residual)/d))


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest((HERE/f).read_bytes()) for f in ("height231.py","peel227.py")}
    result = bounds()
    print(result)
    save("height231.json",encoded(dict(inputs=src,unit=U,values=result)),write)


if __name__=="__main__":
    run(mode())
