"""Spatial Hecke tests. Keep the infinite-wave bounds separate from finite substitutions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
from flint import arb, acb, ctx
import json
from peel227 import lock, need, mode, save, encoded

T = 10**12
E = 10**16
MODES = [(a, b) for a in range(2, 24) for b in range(1, a) if a*a+b*b <= 529]


def up(z):
    return int(z.upper().ceil().unique_fmpz())


def down(z):
    return -up(-z)


def base():
    return arb(1)/7, arb(1)/11


def angular(a, b, u, v):
    def f(j, z):
        return (2*j*arb.pi()*z).sin()
    return f(a, u)*f(b, v)-f(b, u)*f(a, v)


def main_mode(seed, x, upper=False):
    # K* = exp(pi*r/2) K_{i r}. At the seed, pay the derivative
    # uniformly over the entire spectral window, not the fitted point.
    r = arb(seed)
    need(r+arb(1)/10**7 < 35, "spectral window")
    a = arb(1)
    v = x*a.sin()
    derivative = (35*a-v).exp()*(a*(arb.pi()/(2*v)).sqrt()+1/v)
    actual = acb(x).bessel_k(acb(0, r)).real*(arb.pi()*r/2).exp()
    return actual+(1 if upper else -1)*derivative/10**7


def reference(row, split, split_height=7, upper=False):
    # Bound psi or D_(2+i) psi at the chosen point. Work with W21 = 1.
    R = row["ratio"]
    h = split_height if split else 3
    u, v = base()
    s = arb(5).sqrt()
    leading = ((2*arb.pi()*u).cos()+(2*arb.pi()*v).cos() if split
               else abs(angular(2, 1, u, v)))
    x = 2*arb.pi()*h*(1 if split else s)
    need(leading > 0, "reference orientation")
    first = h*leading*main_mode(row["seed"], x, upper)
    # For split, a single complex coefficient c_mu costs R |mu|/8.
    # Two operators, each with at most one divisor correction at that mode.
    cap = R*(s+1/s)/4 if split else arb(R)
    slope = 2*arb.pi()*h*arb(1).sin()
    def envelope(length):
        z = slope*length
        return h*cap*length*(35-z).exp()*(arb.pi()/(2*z)).sqrt()
    loss = arb(0)
    for a in range(-3, 4):
        for b in range(-3, 4):
            m = a*a+b*b
            if m >= 16:
                continue
            if (split and m > 1) or (not split and a > b > 0 and m != 5):
                loss += envelope(arb(m).sqrt())
    # Shell [j,j+1) contains <= (2j+3)^2 points. Drop the root
    # factor, bound length above by j+1 and use a decreasing ratio.
    need(4*slope > arb.pi()/2, "tail root")
    ratio = arb(13**2*6)/(11**2*5)*(-slope).exp()
    need(ratio < 1, "tail ratio")
    loss += h*cap*11**2*5*(35-4*slope).exp()/(1-ratio)
    return first, loss


def certify(row, boxes, split):
    first, loss = reference(row, split)
    ref = first-loss
    low, high = boxes["mode13" if split else "mode10"]
    need(low*high > 0, "target straddles zero")
    least, most = sorted((arb(abs(low))/T, arb(abs(high))/T))
    # A +/- B with B=t*A. After independent raw sample errors, pay the
    # maximum l1 cost of a mixture before the two independent log errors.
    fee = (12/arb(5).sqrt()+28/arb(13).sqrt() if split else 1+3/arb(2).sqrt())
    p = arb(12)/1000
    gap = least.min(1) - p*most.max(1)   # tanh(p) < p
    nonzero = (1-most).max(least-1)
    budget = ref*gap.min(nonzero) if ref > 0 and gap.min(nonzero) > 0 else arb(0)
    safe = max(0, down(budget/fee*E)-1)
    need(fee < 14, "coarse common budget")
    return dict(first_floor=down(first*E), tail_ceiling=up(loss*E),
                reference_floor=down(ref*E), raw_safe=safe, margin=down(budget*E),
                sign=1 if low > 0 else -1)


def spatial(row):
    # Evaluate actual branches separately from the arithmetic proof.
    # Truncated numerical input, with no Hecke-based filling of missing modes.
    r = arb(row["r"])
    scale = (arb.pi()*r/2).exp()
    coeffs = [arb(z) for z in row["coefficients"]]
    need(len(coeffs) == len(MODES), "modes")
    kernels, visits = {}, []
    def wave(u, v, h, m_height):
        visits.append(m_height)
        total = arb(0)
        for (a, b), c in zip(MODES, coeffs, strict=True):
            m = a*a+b*b
            key = m, m_height
            if key not in kernels:
                x = 2*arb.pi()*arb(m).sqrt()*h
                kernels[key] = h*scale*acb(x).bessel_k(acb(0, r)).real
            total += kernels[key]*c*angular(a, b, u, v)
        return total
    u, v = base()
    def op(a, b, h):
        n = a*a+b*b
        t = arb(n).sqrt()
        # All used norms are prime. Rational integers 0..n-1 represent O/(a+ib).
        values = [wave(a*u-b*v, b*u+a*v, h*t, (h, n))]
        for j in range(n):
            values.append(wave((a*(u+j)+b*v)/n, (a*v-b*(u+j))/n, h/t, (h, -n)))
        return [z/t for z in values]
    ax = wave(u, v, arb(3), (3, 1))
    parts = op(1, 1, 3)
    bx = -sum(parts)
    ay = sum(op(2, 1, 7))-sum(op(2, -1, 7))
    by = sum(op(3, 2, 7))-sum(op(3, -2, 7))
    need(len(visits) == 44, "sample count")
    out = []
    for i, (a, b) in enumerate(((ax, bx), (ay, by))):
        need(abs(a) > 0 and abs(a+b) > 0 and abs(a-b) > 0, "zero or unresolved")
        d = abs((a+b)/(a-b)).log()
        out.append(dict(ratio_floor=down(T*b/a), residual_ceiling=up(E*abs(b/a-coeffs[i+1])),
                        log_floor=down(T*abs(d)), sign=1 if d > 0 else -1))
    # Drop one translate at the ramified prime without any recalibration.
    broken = (bx+parts[-1])/ax
    return dict(direct=out, dropped_residual_floor=down(T*abs(broken-coeffs[1])),
                dropped_wrong=bool(broken*coeffs[1] < 0))


def run():
    ctx.prec = 288
    ctx.threads = 1
    def packet(name):
        return json.loads(lock(name+"271.json"))["rows"][:8]
    results = []
    for i, (wall, row, boxes, trial) in enumerate(zip(
            *(packet(k) for k in ("wall", "field", "tight", "trials")), strict=True), 4):
        need(wall["inside"] and boxes["simple"] and trial["id"] == i and
             wall["seed"] == row["seed"] == boxes["seed"] == trial["seed"], "prior window")
        cert = [certify(row, boxes, split) for split in (False, True)]
        data = spatial(trial)
        print(i, "safe ticks", [z["raw_safe"] for z in cert],
              "direct error ticks", [z["residual_ceiling"] for z in data["direct"]], flush=True)
        results.append(dict(id=i, bounds=cert, **data))
    return dict(scale=E, ratio_log_drop_scale=T, cost=[4, 40], rows=results)


if __name__ == "__main__":
    create = mode()
    save("field273.json", encoded(run()), create)
