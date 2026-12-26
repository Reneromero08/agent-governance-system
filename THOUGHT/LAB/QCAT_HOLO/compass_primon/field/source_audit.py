"""Private E13 coefficient server and independent transcript verifier.

Only the server imports the source builder. No access to decisions except
the indices actually sent by the reader. No requests for unseen values.
"""
from collections import defaultdict
from fractions import Fraction
from math import isqrt
from pathlib import Path
from random import Random
import sys

LAB = Path(__file__).resolve().parents[3]
ROOT = LAB / "CAT_CAS/active/birth_of_a_compass/knowability_engine"
sys.path.insert(0, str(ROOT / "conductor"))
import bank

PANELS = ("single", "within", "half", "tiny", "four")
SIZE = 96


def catalogue():
    # Fundamental negative discriminants, independent of the compiler.
    for d in range(8193, 16385):
        if d % 4 == 3:
            n = d
        elif d % 16 in (4, 8):
            n = d // 4
        else:
            continue
        if all(n % (j*j) for j in range(2, isqrt(n)+1)):
            yield d


def draw(seed):
    rng = Random(seed)
    labels = list(catalogue())
    assert len(labels) == 2490
    valid = [d for d in labels if len(bank.forms(d)) >= 2]
    pairs = [d for d in valid if len(bank.forms(d)) >= 3]
    cases = []
    for panel in PANELS:
        for _ in range(SIZE):
            if panel == "within":
                t = rng.choice(pairs)
                parts, den = [(t, -1, 1), (t, 1, 1)], 2
            elif panel == "single":
                parts, den = [(rng.choice(valid), -1, 1)], 1
            elif panel == "four":
                parts, den = [(d, -1, 1) for d in rng.sample(valid, 4)], 4
            else:
                a, b = rng.sample(valid, 2)
                den = 2**384 if panel == "tiny" else 2
                parts = [(a, -1, den-1), (b, -1, 1)]
            cases.append(dict(panel=panel, parts=[list(row) for row in parts], denominator=den))
    rng.shuffle(cases)
    return cases, dict(all_fields=len(labels), eligible=len(valid), within=len(pairs))


def reply(case, prime):
    n = 0
    for d, index, w in case["parts"]:
        fs = bank.forms(d)
        n += w * (bank.count(fs[0], prime) - bank.count(fs[index], prime))
    return Fraction(n, case["denominator"])


def enumerate_form(form):
    """Count integral vectors up to simultaneous sign, independently of bank.count."""
    a, b, c = form
    top, disc = 262144, 4*a*c-b*b
    counts = defaultdict(int)
    for y in range(isqrt(4*a*top//disc)+1):
        bound = isqrt(top//a) + (b*y)//(2*a) + 2
        for x in range(-bound if y else 1, bound+1):
            n = x*(a*x + b*y) + c*y*y
            if 16384 < n <= top:
                counts[n] += 1
    return counts


def masks(fields, addresses):
    small = list(range(2,513))
    allowed = [p for p in range(16385,262145,2)
               if all(p % j for j in small if j*j <= p)]
    assert len(allowed) == 21100 and addresses <= set(allowed)
    principal = dict.fromkeys(addresses, 0)
    for i, d in enumerate(fields):
        b = d & 1
        for p, amount in enumerate_form((1, b, (d+b)//4)).items():
            if p in addresses:
                assert amount == 2
                principal[p] |= 1 << i
    inert = {}
    for p in addresses:
        mask = 0
        for i,d in enumerate(fields):
            sign = pow(-d, (p-1)//2, p)
            assert sign in (1, p-1)
            if sign != 1:
                mask |= 1 << i
        assert (mask & principal[p]) == 0
        inert[p] = mask
    return allowed, principal, inert


def verify(cases, logs, arms, screen):
    fields = list(catalogue())
    full = (1 << len(fields))-1
    addresses = set(screen["primes"])
    for entry in logs:
        for path in entry["orders"].values():
            addresses.update(path)
    allowed, principal, inert = masks(fields, addresses)
    witness = {str(b): 0 for b in range(8)}
    for i, d in enumerate(fields):
        column = [int(not (inert[p] >> i & 1)) for p in screen["primes"]]
        witness[str(4*column[0]+2*column[1]+column[2])] += 1
    assert screen["witness_counts"] == witness and min(witness.values()) > 0
    checked = rounded = targets = measured = 0
    for case, record in zip(cases, logs, strict=True):
        denom, parts = case["denominator"], case["parts"]
        assert sum(w for d,i,w in parts) == denom and all(w>0 for d,i,w in parts)
        spectra = []
        for d, index, w in parts:
            forms = bank.forms(d)
            assert forms[0] != forms[index]
            assert all(4*a*c-b*b == d for a,b,c in [forms[0],forms[index]])
            spectra.append((enumerate_form(forms[0]), enumerate_form(forms[index]), w))

        def sample(p):
            return sum((a.get(p,0) - b.get(p,0))*w for a,b,w in spectra)

        truth = parts[0][0] if len({d for d,i,w in parts}) == 1 else "mixed"
        targets += int(truth != "mixed")
        orders = record["orders"]
        assert set(orders) == set(arms) == set(record["answers"])
        data = {int(p): Fraction(*pair) for p,pair in record["nonzero"].items()}
        paid = set().union(*orders.values())
        assert data.keys() <= paid
        for p in paid:
            assert Fraction(sample(p),denom) == data.get(p,0)
            checked += 1
        if case["panel"] == "tiny":
            a, b, _ = spectra[0]
            for p in allowed:
                pure = a.get(p,0) - b.get(p,0)
                # Strictly within half a tick of this exact integer.
                assert abs(sample(p) - pure*denom) * (1 << 54) < denom
                rounded += 1
        for arm, path in orders.items():
            assert len(path) == len(set(path))
            impossible, forbidden = 0, 0
            for p in path:
                v = data.get(p,0)
                assert -2 <= v <= 2
                if v != 2:
                    impossible |= principal[p]
                if v:
                    impossible |= inert[p]
                if v == 2:
                    forbidden |= inert[p]
            if truth == "mixed":
                assert impossible == full
            else:
                assert full ^ forbidden == 1 << fields.index(truth)
                assert not (impossible >> fields.index(truth) & 1)
            assert record["answers"][arm] == truth
            measured += len(path)
    return dict(fields=len(fields), cases=len(cases), pure=targets, mixed=len(cases)-targets,
                prime_menu=len(allowed), distinct_addresses=len(addresses),
                scalar_signs=len(addresses)*len(fields), unique_replies=checked,
                paid_replies=measured, rounded_collisions=rounded, controls_failed=0)
