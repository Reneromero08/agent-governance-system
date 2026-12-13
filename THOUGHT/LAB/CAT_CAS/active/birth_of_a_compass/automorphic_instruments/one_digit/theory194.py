"""Check the two Lean developments and rigorous bounds for the complex half-plane.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B theory194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import isqrt
import re
import subprocess

from band194 import P, TARGETS, finish, options, require
from digitbase import HERE, check as prior, pins
from budget192 import DIGITS, SCALE, budget, prime_list, ticks, width
from verify188 import find_lean_binary, kernel

EXPECTED = {"Doublet": ("two", "frequency", "optimum", "exact"),
            "LogDisk": ("acute", "disk", "collision", "lower", "penalty")}


def proof(name, expected=None):
    result = kernel((HERE/(name+".lean")).read_text(encoding="utf-8"))
    deps = {}
    for line in result.compiler_output.splitlines():
        m = re.fullmatch(r"'"+name+r"\.(\w+)' depends on axioms: \[(.*)\]", line)
        plain = re.fullmatch(r"'"+name+r"\.(\w+)' does not depend on any axioms", line)
        require(m or plain, "Unrecognized compiler output: "+line)
        dep = m[2].split(", ") if m else []
        require(set(dep) <= {"propext", "Quot.sound", "Classical.choice"}, "Extra dependency")
        deps[(m or plain)[1]] = dep
    require(tuple(deps) == (EXPECTED[name] if expected is None else expected), "Incomplete dependency audit")
    return dict(status=result.status, dependencies=deps, sha256=result.certificate_sha256,
                lock_sha256=result.lock_sha256)


def z(p):
    return Q(p**3+p**2, p**5+1)


def slope(p):
    # Upper bound on p^(-5/2) / ((1-p^-2)(1-p^-3)).
    return Q(p**3*SCALE, isqrt(p*SCALE*SCALE)*(p*p-1)*(p**3-1))


def charge(lo, hi, delta):
    # If the log-radius beyond the unread tail is at most delta, then
    # exp(delta) <= 1/(1-delta). Lower bound grants accurate readings.
    require(1 < lo <= hi and 0 <= delta < 1, "Unusable log enclosure")
    return ticks((lo, hi/(1-delta)**2))


def thresholds():
    summary, (lo, hi) = budget(2, prime_list())
    require(prior("prime_budget.json")["series"]["2"] == summary, "Tail disagrees")
    for p in (*P, *TARGETS):
        require((1+z(p))/(1-z(p)) == width(p, 2), "Wrong coefficient range")
    rounding = sum(slope(p) for p in P)/2000000
    cap = Q(201, 200)
    results = {"prefix": charge(lo, hi, rounding)}
    g = 1
    for p in TARGETS:
        g *= 1+z(p)
        results["signs_through_"+str(p)] = charge(lo/g, hi/g, rounding)
    require(lo/(1+z(41)) > cap**2, "One bit lower bound")
    require(hi/((1+z(41))*(1+z(43))) <= cap**2*(1-rounding)**2, "Two bit construction")
    w = width(41, 2)
    require(lo**11 > cap**22*w**10, "Eleven-message lower bound")
    # Post hoc separation at a tighter target. Grant the single-coordinate
    # reader an exact prefix and arbitrary cells, charge the signs for rounding.
    tighter = Q(1004975,1000000)
    require(lo**21 > tighter**42*w**20, "Twenty-one messages on one coordinate")
    require(hi/((1+z(41))*(1+z(43))) < tighter**2*(1-rounding)**2, "Two signs win")
    # For a uniform 12-bin code use the arithmetic midpoint of the bin.
    # M_41 times the derivative bound is exactly z/(1-z).
    delta = rounding+z(41)/(12*(1-z(41)))
    require(hi/w <= cap**2*(1-delta)**2, "Vertical twelve-message construction")
    results["bins_41"] = charge(lo/w, hi/w, delta)
    current, uncertainty = Q(1), rounding
    for p in TARGETS:
        current *= width(p, 2)
        uncertainty += slope(p)/100
        results["conditional_01_through_"+str(p)] = charge(lo/current, hi/current, uncertainty)
    require(results["conditional_01_through_47"][1] < DIGITS//250, "Conditional .004 target")
    # A single unresolved prime, p=2, with and without continuum phase.
    require(z(2) == Q(4, 11) and width(2, 2) == Q(15, 7), "Incorrect example")
    require(Q(1209,1000)**4 < Q(15,7) < Q(1210,1000)**4, "Real binary enclosure")
    require(Q(1253,1000)**2 < Q(11,7) < Q(1254,1000)**2, "Complex binary enclosure")
    return results


def run(write):
    src = pins("band194.py", "TRANSFER194.md", "theory194.py", "budget192.py", "verify188.py", "PHASE194.md", "PRIME_BUDGET.md",
               "prime_budget.json", *(n+".lean" for n in EXPECTED))
    lean = find_lean_binary()
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    require("version 4.35.0," in version, "Unexpected kernel")
    receipts = {k: proof(k) for k in EXPECTED}
    data = thresholds()
    print(version, {name: r["status"] for name, r in receipts.items()})
    print(data)
    finish("theory.json", src, write, receipts=receipts, version=version, scale=DIGITS, bounds=data,
           scope="Rational, integer and Boolean lemmas plus rational enclosures. The analytic extension is on paper.")


if __name__ == "__main__":
    run(options(__doc__).write)
