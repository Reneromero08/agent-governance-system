"""Reject infeasible tolerance intervals on the original estimates from both bands.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B bound_audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import json
import re

from digitbase import HERE, check, finish, options, pins, require
from exchange188 import align
from verify188 import kernel

PRIMES = (41, 43, 47)
EPS = Q(1, 100)


def certify(p, y, eps):
    # Entire closed interval [y-eps, y+eps] misses the allowed interval.
    require(p > 0 and eps >= 0, "Invalid margin inputs")
    d = max(Q(0), abs(y)-eps)
    k = (p+1)**2
    lhs, rhs = p*d.numerator**2, k*d.denominator**2
    require((lhs > rhs) == (p*(d*d) > k), "Integer comparison")
    if lhs <= rhs:
        return None
    require(d <= y-eps or d <= -y-eps, "Wrong side of interval")
    return dict(p=p, y=str(y), d=str(d), lhs=lhs, rhs=rhs)


def panel(prefix, key, arm):
    path = prefix+"choices.json"
    check(path)
    # Read the written decimal literally. Decide before loading the reference.
    rows = json.loads((HERE/path).read_bytes(), parse_float=Q)["rows"]
    by_packet, unbuffered = {}, set()
    for i, row in enumerate(rows):
        for p, y in zip(PRIMES, row[key]["wide"]["raw"], strict=True):
            if certify(p, y, Q(0)):
                unbuffered.add(i)
            proof = certify(p, y, EPS)
            if proof:
                by_packet.setdefault(i, []).append(proof)
    require(by_packet.keys() <= unbuffered, "Adding margin enlarged the rejection set")
    forms = align(check(prefix+"catalogue.json")["forms"], check(prefix+"public.json")["packets"])
    require(len(forms) == len(rows), "Incomplete packet list")
    failures = check(prefix+"results.json")["weights"][arm]
    evidence, certified = [], {p: [] for p in PRIMES}
    for i, proofs in by_packet.items():
        idx = forms[i]["index"]
        evidence.append(dict(index=idx, packet_offset=i, witnesses=proofs))
        for v in proofs:
            p = v["p"]
            require(idx in failures["errors"]["x"+str(p)]["missed"], "Numerical reference conflict")
            certified[p].append(idx)
    ids = {e["index"] for e in evidence}
    missed = set(failures["missed"])
    return dict(n=len(rows), certified={str(p): sorted(s) for p, s in certified.items()},
                rejected=sorted(ids), other_misses=sorted(missed-ids),
                lost_with_margin=sorted(forms[i]["index"] for i in unbuffered-by_packet.keys()),
                rows=evidence)


def run(write):
    src = pins("bound_audit.py", "Margin.lean", "exchange188.py", "verify188.py",
               *(p+n+".json" for p in ("", "t190_")
                 for n in ("choices", "catalogue", "public", "results")))
    require(certify(1, 2+EPS, EPS) is None and certify(1, -2-EPS, EPS) is None, "Equality")
    require(certify(1, -2-2*EPS, EPS) and certify(1, 2+2*EPS, EPS), "Strict inequality")
    require(certify(47, Q(0), EPS) is None, "Zero straddled")
    proof = kernel((HERE/"Margin.lean").read_text(encoding="utf-8"))
    match = re.fullmatch(r"'Margin.reject' depends on axioms: \[(.*)\]", proof.compiler_output.strip())
    require(match and set(match[1].split(", ")) <= {"propext", "Quot.sound", "Classical.choice"},
            "Unverified dependencies")
    panels = {"188": panel("", "base", "none"), "190": panel("t190_", "original", "original")}
    for key, result in panels.items():
        print(key, {k: v for k, v in result.items() if k != "rows"})
    finish("margin.json", src, write, panels=panels, tolerance=str(EPS), status=proof.status,
           dependencies=match[1].split(", "), sha256=proof.certificate_sha256, lock_sha256=proof.lock_sha256,
           scope="Rational implication under a supplied bound. The analytic estimate is justified separately.")


if __name__ == "__main__":
    run(options(__doc__).write)
