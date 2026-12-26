"""A query policy with no bank or field labels. Replies are binary logs.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: E9 reflection operation, arithmetic envelope, bit contract.
VERIFICATION INPUTS: none. Only the bounded comparator gets an upper limit.
"""
from flint import arb as R, ctx

ctx.prec = 320
BITS = 40
UNIT = 2**BITS
LN2 = R(2).log()


def err(j):
    return (1+R(2)/(j-2))*R(2)**(1-j)


def adjacent(u):
    m = (u-1).bit_length()+6
    return m, m+1


def guard(t, m, n):
    # All normalized readings are in units of the proposed discriminant.
    x, y = 1-R(1)/t, 1+R(1)/t
    a, b = err(m), err(n)
    low = (1-x**n)/(1-x**m)*(1+b)/(1-a)
    high = (y**n-1)/(y**m-1)*(1-b)/(1+a)
    if not low < high:
        raise ArithmeticError("no slope separation")
    return (high+low)/2, (high-low)*(1-x**m)*(1-a)/2


def read(ask, policy, cap=None):
    if (policy == "bounded") != (cap is not None):
        raise ValueError("scope")
    calls = []
    def get(j, side):
        code = ask(j, side)
        if type(code) is not int:
            raise TypeError("integer replies only")
        calls.append([j, side, code])
        return R(code, 1)/UNIT
    def exp2(z):
        return (LN2*z).exp()
    def verdict(state, **extra):
        return dict(state=state, calls=calls, cap=cap, **extra)
    if policy == "five":
        # Under any one-field explanation W3 = d^3 R3 >= d^3 / 4.
        cap = int(exp2((get(3, "W")+2)/3).upper().ceil().unique_fmpz())
    if policy in ("five", "bounded"):
        m, n = adjacent(cap)
    elif policy == "four":
        m = 3
    else:
        raise ValueError(policy)
    rm, wm = get(m, "R"), get(m, "W")
    estimate = exp2((wm-rm)/m)
    t = int(estimate.lower().ceil().unique_fmpz())
    top = int(estimate.upper().floor().unique_fmpz())
    if t > top or (cap and t > cap):
        return verdict("outside", reason="no common integer")
    if t != top:
        return verdict("unresolved", reason="more than one integer")
    if policy == "four":
        n = 6*t
    slope, margin = guard(t, m, n)
    rn, wn = get(n, "R"), get(n, "W")
    logt = R(t).log()/LN2
    s = exp2(wn-n*logt)-exp2(rn)-slope*(exp2(wm-m*logt)-exp2(rm))
    if s < 0:
        raise ArithmeticError("inconsistent input under mixture model")
    ceiling = min(R(1), (s/margin).upper())
    return verdict("outside" if s > 0 else "unresolved", candidate=t,
                   score=[float(s.lower()), float(s.upper())],
                   margin=float(margin), mass_upper_display=float(ceiling))
