"""Reconstruct positive relations and design binary questions without source access.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: small-order lessons or anonymous shuffled coefficient values.
VERIFICATION INPUTS: none. No forms, field, prime labels or target queries.
"""
from fractions import Fraction as Q
from functools import lru_cache
import json
from math import isqrt
import sys


def unique(eqs, width):
    basis = {}
    for row in eqs:
        v = list(map(Q, row))
        for i in range(width):
            if not v[i]:
                continue
            if i not in basis:
                basis[i] = [a/v[i] for a in v]
                break
            v = [a-v[i]*b for a, b in zip(v, basis[i], strict=True)]
        else:
            if v[-1]:
                raise ValueError("inconsistent index")
    if len(basis) != width:
        raise ValueError("underdetermined")
    sol = [0]*width
    for i in reversed(range(width)):
        r = basis[i]
        s = r[-1]-sum(a*b for a, b in zip(sol, r[:-1], strict=True))
        if s.denominator != 1:
            raise ValueError("nonintegral rule")
        sol[i] = int(s)
    return sol


def infer(lessons):
    eqs = []
    for i, row in enumerate(lessons):
        e = row["depth"]
        if e:
            a, rep = lessons[i-e]["values"][1], int(e > 1)
            ratio = Q(row["classes"], lessons[i-1]["classes"])
            eqs.append([1, row["p"], a, rep, a*rep, ratio])
    choices = []
    for stride in (1, 2):
        for op in ("parity", "zero", "unit"):
            before, after = set(), set()
            for row in lessons:
                e = row["depth"]
                for j in range(1, 1+6//stride):
                    x = row["values"][stride*j]
                    bit = {"parity": x % 2, "zero": int(x == 0), "unit": int(x == 1)}[op]
                    (after if 0 < e <= j else before).add(bit)
            if len(before) == len(after) == 1 and before != after:
                choices.append(dict(stride=stride, operation=op,
                                    before=before.pop(), after=after.pop()))
    chosen, = choices
    return dict(features=["1", "q", "a(q)", "repeat", "a(q)*repeat"],
                index=unique(eqs, 5), bit=chosen, lessons=len(lessons))


def subtract(v, coeff, u):
    for j, a in u.items():
        v[j] = v.get(j, 0)-coeff*a
        if v[j] == 0:
            del v[j]


def relations(rows):
    # Sparse elimination, with no parent list or prespecified row weights.
    basis, deps, work = {}, {}, 0
    for i in sorted(range(len(rows)), key=lambda j: len(rows[j])):
        v, origin = rows[i].copy(), {i: Q(1)}
        while v:
            col = min(v)
            if col not in basis:
                k = v[col]
                basis[col] = ({j: a/k for j, a in v.items()},
                              {j: a/k for j, a in origin.items()})
                break
            line, weights = basis[col]
            alpha = v[col]
            subtract(v, alpha, line)
            subtract(origin, alpha, weights)
            work += 1
        else:
            del origin[i]
            if not all(w < 0 and w.denominator == 1 for w in origin.values()):
                raise ValueError("no positive integral representation")
            deps[i] = sorted((j, int(-w)) for j, w in origin.items())
    return deps, work


def group(rows):
    child = {}
    for i, line in enumerate(rows):
        if len(line) == 1:
            j, = line
            child[j] = i
    return {i: sorted((child[j], int(v/rows[child[j]][j])) for j, v in line.items())
            for i, line in enumerate(rows) if len(line) > 1}


def is_prime(n):
    return n > 1 and all(n % j for j in range(2, isqrt(n)+1))


def hypotheses(h, weights):
    # For unramified primes the reference total at q is either 0 or 2.
    # Enumerate the complete inverse of the learned local index rule.
    a, b, c, d, e = weights
    if b != 1:
        raise ValueError("no certified enumeration bound")
    upper = h-min(a, a+2*c)
    steps = []
    for q in range(5, upper+1):
        if not is_prime(q):
            continue
        for base in (0, 2):
            step = a+b*q+c*base
            more = step+d+e*base
            if min(step, more) < 2:
                raise ValueError("non-increasing")
            power = q
            while h % step == 0:
                steps.append((q, step, power))
                power *= q
                step *= more

    def walk(remaining, low, value):
        if remaining == 1:
            yield value
            return
        for q, step, power in steps:
            if q > low and remaining % step == 0:
                yield from walk(remaining//step, q, value*power)
    return sorted({1, *walk(h, 1, 1)})


@lru_cache(None)
def blocks(f):
    r = []
    for q in range(2, f+1):
        if q > f:
            break
        power = 1
        while f % q == 0:
            f //= q
            power *= q
        if power > 1:
            r.append(power)
    return tuple(r)


def response(f, m, bit):
    # Multiplicativity for coprime square factors. The retained observable
    # must be compatible with this product, including the neutral reply.
    if bit["operation"] != "parity" or bit["before"] != 1:
        raise ValueError("unavailable product law")
    return bit["after"] if any(m % k == 0 for k in blocks(f)) else bit["before"]


def questions(options, bit, policy):
    pool = {}
    for m in range(2, 128):
        if policy != "all" and len(blocks(m)) != 1:
            continue
        signature = tuple(response(f, m, bit) for f in options)
        if len(set(signature)) > 1:
            pool.setdefault(signature, m)

    @lru_cache(None)
    def tree(indices):
        if len(indices) == 1:
            return 0, 0, {"f": options[indices[0]]}
        best = None
        for sig, m in pool.items():
            left = tuple(j for j in indices if not sig[j])
            right = tuple(j for j in indices if sig[j])
            if not left or not right:
                continue
            l, r = tree(left), tree(right)
            key = 1+max(l[0], r[0]), max(m, l[1], r[1]), m
            if best is None or key < best[0]:
                best = key, {"root": m, "0": l[2], "1": r[2]}
            if policy == "first":
                break
        return ((1000, 1000, {"unresolved": list(indices)}) if best is None else
                (best[0][0], best[0][1], best[1]))

    # Recompute the smallest attainable maximum root at the optimum depth.
    # A shallower subtree may spend extra depth to lower its own maximum.
    @lru_cache(None)
    def capped(indices, depth):
        if len(indices) == 1:
            return 0, {"f": options[indices[0]]}
        if len(indices) > 2**depth:
            return 1000, {}
        best = (1000, 1000)
        answer = {}
        for sig, m in pool.items():
            left = tuple(j for j in indices if not sig[j])
            right = tuple(j for j in indices if sig[j])
            if not left or not right:
                continue
            l, r = capped(left, depth-1), capped(right, depth-1)
            key = max(m, l[0], r[0]), m
            if key < best:
                best = key
                answer = {"root": m, "0": l[1], "1": r[1]}
        return best[0], answer

    start = tuple(range(len(options)))
    depth, maximum, obj = tree(start)
    if policy != "first" and depth < 1000:
        maximum, obj = capped(start, depth)
    return dict(depth=depth, maximum=maximum, tree=obj,
                splits=len(pool), states=tree.cache_info().currsize+capped.cache_info().currsize)


def forecast(matrix, rule):
    rows = [{j: Q(x) for j, x in enumerate(row) if x} for row in matrix]
    if any(not r for r in rows):
        return {"abstain": "uncovered row"}
    deps, steps = relations(rows)
    fast = group(rows)
    if deps != fast:
        raise ValueError("support comparison")
    values = {sum(w for _, w in row) for row in deps.values()} or {1}
    h, = values
    options = hypotheses(h, rule["index"])
    return dict(links=deps, steps=steps, grouping_matches=True, ratio=h, possibilities=options,
                plans={k: questions(options, rule["bit"], k) for k in ("all", "powers", "first")})


if __name__ == "__main__":
    for line in sys.stdin:
        data = json.loads(line)
        result = infer(data["lessons"]) if "lessons" in data else forecast(data["matrix"], data["rule"])
        print(json.dumps(result, separators=(",", ":"), sort_keys=True))
