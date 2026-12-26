"""OFF-FRAME. Grade sealed predictions by independent form descent and lattice sums.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from functools import lru_cache
from math import gcd, isqrt, log
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from bank import forms, count, check, packet, mass
from freeze import encode
from infer import response

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"companion"))
sys.path.insert(0, str(HERE.parents[1]/"neon_compass_aids/catos/v4/python"))
from derive import reduce_form
from arithmetic_lfunc_v42 import ppf

SEAL = json.loads((HERE/"forecast.json").read_text())
BIT = SEAL["rule"]["bit"]


def factors(n):
    ans = []
    for q in range(2, n+1):
        while n % q == 0:
            n //= q
            ans.append(q)
    return ans


def ancestor(form, f):
    a, b, c = form
    for p in factors(f):
        if a % p == 0:
            a, b, c = c, -b, a
        # Shear before dividing one coordinate. Only odd conductors here.
        j = -b*pow(2*a, -1, p) % p
        b, c = b+2*a*j, c+j*b+j*j*a
        check(b % p == c % (p*p) == 0, ("descent", form, f))
        b, c = b//p, c//(p*p)
    return reduce_form(a, b, c)


@lru_cache(None)
def lattice(form, top):
    # Independent of the perfect-square routine that built the prime columns.
    a, b, c = form
    series = [0]*(top+1)
    for y in range(isqrt(4*a*top//(4*a*c-b*b))+1):
        bound = isqrt(top//a)+y+1
        for x in range(-bound if y else 1, bound+1):
            n = a*x*x+b*x*y+c*y*y
            if n <= top:
                series[n] += 1
    return tuple(series)


def amplitudes(d, f, mode):
    for g in forms(d*f*f):
        coeff = mass(g)
        if mode == "quartic":
            check(d == 39, "quartic field")
            coeff *= {(1, 1, 10): 1, (2, 1, 5): 0, (3, 3, 4): -1}[ancestor(g, f)]
        yield g, coeff


def read(d, f, mode, n):
    return sum(w*count(g, n) for g, w in amplitudes(d, f, mode))


def run_tree(policy, d, actual, mode):
    tree = policy["tree"]
    path = []
    while "root" in tree:
        m = tree["root"]
        n = m**BIT["stride"]
        val = read(d, actual, mode, n)
        parity = val % 2
        check(parity == response(actual, m, BIT), ("prediction", d, actual, m, val))
        path.append([m, val, parity])
        tree = tree[str(parity)]
    check(tree.get("f") == actual, ("wrong leaf", d, actual, path, tree))
    return path


def audit_bank(item):
    minus_d, f = item["archive"]
    d = -minus_d
    data, order, _ = packet(d, f, 61483)
    check(hashlib.sha256(encode(data).encode()).hexdigest() == item["input_sha256"], "input drift")
    fs = forms(d)
    info = item["forecast"]
    expected = {}
    shapes = []
    actual_off = nlink = 0
    if f > 1:
        for j, g in enumerate(forms(d*f*f)):
            root = ancestor(g, f)
            i = fs.index(root)
            w, rem = divmod(mass(g), mass(root))
            check(not rem, "folded weights")
            expected.setdefault(i, []).append((len(fs)+j, w))
        learned = {order[int(i)]: sorted((order[j], w) for j, w in group)
                   for i, group in info["links"].items()}
        check(learned == expected and len(learned) == len(fs), "bad ancestry")
        for i, group in learned.items():
            check(len(group) > 1, "individual-row match")
            nlink += len(group)
            # Store orbit sizes, in bijection with the observed entries 2/size.
            # Verify the entire prime column, not just the linear relation.
            for j, _ in group:
                ir, jr = order.index(i), order.index(j)
                col, = (k for k, x in enumerate(data[jr]) if x)
                check(data[ir][col] == 2//mass(fs[i]) and
                      data[jr][col] == 2//mass(forms(d*f*f)[j-len(fs)]) and
                      sum(r[col] != 0 for r in data) == 2, "prime support")
            shapes.append(sorted([mass(fs[i]), mass(forms(d*f*f)[j-len(fs)])] for j, _ in group))
            parent = lattice(fs[i], 128)
            children = [(lattice(forms(d*f*f)[j-len(fs)], 128), w) for j, w in group]
            for n in range(1, 129):
                if gcd(n, f) == 1:
                    check(parent[n] == sum(w*s[n] for s, w in children), ("off", d, f, i, n))
                    actual_off += 1
    else:
        check(info["links"] == {} and info["possibilities"] == [1], "no-change control")

    h = 1
    for p, e in Counter(factors(f)).items():
        chi = 1 if pow((-d) % p, (p-1)//2, p) == 1 else -1
        h *= (p-chi)*p**(e-1)
    check(h == info["ratio"] and f in info["possibilities"], "index")
    runs = []
    for actual in ([1, f] if f > 1 else [1]):
        for mode in (["sum", "quartic"] if d == 39 and f > 1 else ["sum"]):
            paths = {k: run_tree(policy, d, actual, mode) for k, policy in info["plans"].items()}
            runs.append(dict(actual=actual, mode=mode, paths=paths,
                             row_evaluations=len(forms(d*actual**2))*len(paths["all"])))
    return dict(archive=item["archive"], parent_relations=len(expected), child_links=nlink,
                good_checks=actual_off, paths=runs, shape=sorted(shapes))


def derivative_control(d, f, mode):
    # Give the older rule even the true changed primes post hoc.
    primes = sorted(set(factors(f)))
    top = max(primes)**2
    bank = np.zeros(top+1, dtype=float)
    for g, w in amplitudes(d, f, mode):
        bank += w*np.asarray(lattice(g, top))
    check(bank[1] == 1, "normalization")
    gas = ppf.log_derivative(bank)
    out = []
    for p in primes:
        coeff = int(bank[p*p]-bank[p]**2)
        k = (gas[p*p]/log(p)-(gas[p]/log(p))**2)/2
        check(abs(coeff-k) < 1e-10, "CatOS")
        old = read(d, 1, mode, p*p)-read(d, 1, mode, p)**2
        out.append(dict(D=-d, f=f, mode=mode, p=p, old=old, changed=coeff,
                        error=abs(float(k)-coeff), sign_resolves=(old*coeff < 0)))
    return out


def negative():
    # Tests outside the original contract. No inverse call at even f.
    out = []
    for d, f in ((39, 3), (47, 2)):
        n = f*f
        pair = [read(d, k, "sum", n) for k in (1, f)]
        check(pair[0] % 2 == pair[1] % 2 == 1, "outside-domain prediction")
        out.append(dict(D=-d, f=f, n=n, values=pair))
    return out


def audit():
    scores = [audit_bank(item) for item in SEAL["panels"]]
    check(scores[1]["shape"] == scores[2]["shape"], "unequal unlabelled stars")
    gas = []
    for s in scores:
        minus_d, f = s["archive"]
        if f > 1:
            for mode in (["sum", "quartic"] if minus_d == -39 else ["sum"]):
                gas.extend(derivative_control(-minus_d, f, mode))
    trials = [a for s in scores for a in s["paths"]]
    score = {k: sum(s[k] for s in scores) for k in ("parent_relations", "child_links", "good_checks")}
    score.update(targets=len(trials), quartic=sum(a["mode"] == "quartic" for a in trials),
                 charged_rows=sum(a["row_evaluations"] for a in trials),
                 costs={k: sum(len(a["paths"][k]) for a in trials) for k in ("all", "powers", "first")},
                 gas=len(gas), gas_error=max(g["error"] for g in gas),
                 sign_separates=sum(g["sign_resolves"] for g in gas))
    return dict(summary=score, targets=scores, derivative=gas, outside=negative())


if __name__ == "__main__":
    data = audit()
    path = HERE/"results.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as fp:
            fp.write(encode(data)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("audit drift")
    print(data["summary"], data["outside"])
