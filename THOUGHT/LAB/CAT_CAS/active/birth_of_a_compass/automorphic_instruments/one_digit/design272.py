"""Three log magnitudes. Build the instrument without opening a data file.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
import json
import math
import sys


def guard(event, args):
    if event in {"open", "exec", "compile", "input", "builtins.input"} or event.startswith(
        ("os.", "socket.", "ctypes.", "subprocess.", "import")
    ):
        raise PermissionError(event)


P = 0.012
LIMIT = 8907.93
SIDE = 23
TARGET = (10, 13)
DIRECTIONS = sorted((a*a + b*b, a, b)
                    for a in range(2, SIDE+1) for b in range(1, a))
assert [m for m, a, b in DIRECTIONS[:3]] == [5, *TARGET]


def sine(a, b, k):
    # Exact integer power. No angle reduction near the zeros of sine.
    r, i = 1, 0
    for _ in range(k):
        r, i = a*r - b*i, b*r + a*i
    return i / (a*a + b*b)**(k//2)


def clock(target, other):
    # Each comparison needs the other low mode to have its reference phase.
    freq = lambda m: math.log(m / 5) / 2
    step = math.tau / freq(other)
    counts = int(LIMIT / step)
    times = [n * step for n in range(1, counts + 1)]
    kernels = []
    for t in times:
        phi = t*freq(target)
        c, e = [], []
        for m, _, _ in DIRECTIONS[3:]:
            angle = t*freq(m)
            c.append(1 - math.cos(angle))
            e.append(1 - math.cos(angle-phi))
        kernels.append((1-math.cos(phi), c, e))
    return step, kernels


def optimize(j, kernel, weights, tail, remainder):
    step, rows = kernel
    w, v = weights[j], weights[1-j]
    x = abs(w) * math.sqrt(TARGET[j] / 5)
    y = abs(v) * math.sqrt(TARGET[1-j] / 5)
    a, b, f = 1-y, 1+y, sum(tail) + remainder
    if a <= x+f:
        return None
    noise = math.tanh(2*P)
    const = b + x*x/a + 2*(1+x/a)*f + f*f/a
    best = (math.inf, 0)
    for n, (lam, c, e) in enumerate(rows, 1):
        leak = math.sumprod(c, tail) + 2*remainder
        mixed = math.sumprod(e, tail) + 2*remainder
        beta = lam - mixed/a
        if beta <= 0:
            continue
        bound = (leak + f*f/(2*a) + noise*(const+(2-lam)*x))/(abs(w)*beta)
        best = min(best, (bound, n))
    h, n = best
    if not n:
        return None
    return dict(target=TARGET[j], n=n, t=round(n*step, 10),
                sign=1 if w > 0 else -1, sufficient=round(h, 12),
                necessary=round(math.tanh(P)/abs(w), 12))


def design():
    clocks = [clock(m, TARGET[1-j]) for j, m in enumerate(TARGET)]
    table = []
    for k in range(4, 65, 4):
        anchor = sine(2, 1, k)
        angles = [sine(a, b, k) / anchor for m, a, b in DIRECTIONS]
        for sigma in range(4, 15):
            basis = [s * (m/5)**(-sigma/2)
                     for s, (m, _, _) in zip(angles, DIRECTIONS, strict=True)]
            # All directions, including distinct representations of one norm.
            tail = [abs(w)*math.sqrt(m/5)
                    for w, (m, _, _) in zip(basis[3:], DIRECTIONS[3:], strict=True)]
            remainder = (5**((sigma-1)/2) / abs(anchor)
                         * SIDE**(3-sigma)/(sigma-3))
            sites = [optimize(j, clocks[j], basis[1:3], tail, remainder) for j in (0, 1)]
            if None not in sites:
                table.append(dict(order=k, sigma=sigma, sites=sites))
    table.sort(key=lambda d: (max(s["sufficient"] for s in d["sites"]),
                              d["order"], d["sigma"]))
    return dict(noise=P, budget=LIMIT, side=SIDE, orders=16, real_parts=11,
                returns=[len(c[1]) for c in clocks], feasible=len(table),
                winner=table[0], ranked=table)


if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise SystemExit("Run python3 -I -S -B design272.py")
    sys.addaudithook(guard)
    print(json.dumps(design(), indent=2, allow_nan=False))
