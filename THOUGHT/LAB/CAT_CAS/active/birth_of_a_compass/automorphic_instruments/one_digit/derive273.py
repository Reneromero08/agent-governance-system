"""Generate a detector from spatial correspondences. No wave packet or file input.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
import json
import sys


def guard(event, args):
    if event in {"open", "exec", "compile", "input", "builtins.input"} or event.startswith(
        ("os.", "socket.", "ctypes.", "subprocess.", "import")
    ):
        raise PermissionError(event)


def norm(z):
    return sum(x*x for x in z)


def mul(p, q):
    a, b = p
    c, d = q
    return a*c-b*d, a*d+b*c


def conj(z):
    return z[0], -z[1]


def divide(p, q):
    m = norm(q)
    a, b = mul(p, conj(q))
    if not (a % m or b % m):
        return a//m, b//m


def orbit(k):
    # Real part of k*z in the exponential. Units preserve, reflection reverses.
    a, b = k
    for _ in range(4):
        if a > abs(b) > 0:
            return (a, abs(b)), 1 if b > 0 else -1
        a, b = -b, a
    return None, 0


def prime(n):
    return n > 1 and all(n % j for j in range(2, n) if j*j <= n)


def operators():
    for a in range(1, 5):
        for b in range(a+1):
            q = a, b
            if norm(q) <= 17 and (prime(norm(q)) or (b == 0 and prime(a) and a % 4 == 3)):
                yield [q] if divide(q, conj(q)) else [q, conj(q)]


def pullback(mu, qs):
    # For each branch (a*z+b)/d, a*d=q, source frequency k must satisfy
    # k*a/d = mu. Since a or d is 1, all b phases then equal 1.
    # Each branch weight 1/N(d) from the height cancels the residue count.
    row = Counter()
    for q in qs:
        for d in [(1, 0), q]:
            a = divide(q, d)
            k = divide(mul(mu, d), a)
            if k is not None:
                vertex, s = orbit(k)
                if s:
                    row[vertex] += s
    return {v: w for v, w in row.items() if w}


ANCHOR = (2, 1)
ASK = [(3, 1), (3, 2)]
MASK = {ANCHOR, *ASK}
DISK = [(a, b) for a in range(2, 24) for b in range(1, a) if norm((a, b)) <= 23**2]


def graph(qs):
    edges, roots, up, down = {}, [], set(), set()
    for v in DISK:
        row = pullback(v, qs)  # keep outgoing edges even beyond the truncation
        hi = [z for z in row if norm(z) > norm(v)]
        lo = [z for z in row if norm(z) < norm(v)]
        if len(hi) != 1 or len(lo) > 1 or len(row) != len(hi)+len(lo):
            return dict(branch=v, neighbors=sorted(row)), []
        if lo:
            down.add(row[lo[0]])
        else:
            roots.append(v)
        up.add(row[hi[0]])
        edges[v] = hi[0]
    if len(up) != 1 or len(down) != 1 or abs(next(iter(up))) != 1:
        return dict(irregular=True), []
    paths = []
    for v in roots:
        path = []
        while v in edges:
            path.append(v)
            v = edges[v]
        paths.append(path)
    assert sorted(v for path in paths for v in path) == DISK
    # The upward weight is its own reciprocal. Isolate the upward neighbor
    # in each interior row. A missing lower term sets the initial dummy to 0.
    high, low = up.pop(), down.pop()
    return dict(up=high, down=low, path_count=len(roots),
                largest=len(max(paths, key=len))), paths


def simplify(terms):
    c = Counter()
    for sign, word in terms:
        c[tuple(sorted(word))] += sign
    return tuple((s, w) for w, s in sorted(c.items()) if s)


def polynomials():
    words = [w for d in (1, 2) for w in combinations_with_replacement(range(4), d)]
    for w in words:
        yield ((1, w),)
    for w, v in combinations(words, 2):
        for s in (1, -1):
            yield ((1, w), (s, v))


def invariants(up, down):
    # Two copies. The fifth indeterminate is the unknown eigenvalue.
    images = []
    for i in (0, 2):
        images.extend([[(1, (i+1,))], [(up, (4, i+1)), (-down*up, (i,))]])
    for poly in polynomials():
        expanded = []
        for s, w in poly:
            for terms in product(*(images[i] for i in w)):
                z, word = s, ()
                for coeff, term in terms:
                    z *= coeff
                    word += term
                expanded.append((z, word))
        if simplify(expanded) == poly:
            yield poly


def evaluate(poly, state):
    return simplify((s, tuple(state[i] for i in w)) for s, w in poly
                    if all(state[i] is not None for i in w))


def translations(paths, laws):
    # Only chains containing a masked coordinate can supply a masked product.
    chains = [[None]+p for p in paths if MASK.intersection(p)]
    goals = {tuple(sorted((ANCHOR, x))): x for x in [ANCHOR]+ASK}
    plans = {x: set() for x in goals.values()}
    for law, p, q in product(laws, chains, chains):
        for i, j in product(range(len(p)-1), range(len(q)-1)):
            lhs = evaluate(law, p[i:i+2]+q[j:j+2])
            if len(lhs) != 1 or lhs[0][1] not in goals or abs(lhs[0][0]) != 1:
                continue
            sign, key = lhs[0]
            for offset in range(1, min(len(p)-i, len(q)-j)-1):
                state = p[i+offset:i+offset+2]+q[j+offset:j+offset+2]
                rhs = evaluate(law, state)
                if rhs and all(not MASK.intersection(w) for _, w in rhs):
                    plans[goals[key]].add(tuple((s*sign, w) for s, w in rhs))
    return [sorted(plans[x]) for x in [ANCHOR]+ASK]


def cost(formulas):
    sources = sorted({v for poly in formulas for _, w in poly for v in w})
    return (len(sources), max(map(norm, sources)), sum(map(norm, sources))), sources


def beams(poly):
    # Generic polarization primitive. Signed inputs may be reused.
    assert all(abs(s) == 1 and len(w) == 2 for s, w in poly)
    return [[(a, s*gain, b) for s, (a, b) in poly] for gain in (1, -1)]


def derive():
    logs, designs = [], []
    for qs in operators():
        entry, paths = graph(qs)
        logs.append(dict(primes=qs, **entry))
        if not paths:
            continue
        laws = list(invariants(entry["up"], entry["down"]))
        recipes = translations(paths, laws)
        logs[-1].update(laws=laws, recipes=list(map(len, recipes)),
                        relevant=[p for p in paths if MASK.intersection(p)])
        for f in product(*recipes):
            price, modes = cost(f)
            designs.append((price, modes, f, qs))
    price, modes, formulas, qs = min(designs)
    return dict(mask=sorted(MASK), targets=ASK, grammar=sum(1 for _ in polynomials()),
                graphs=logs, candidates=len(designs), primes=qs, price=price, modes=modes,
                formulas=formulas, readings=[beams(poly) for poly in formulas[1:]])


if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise SystemExit("Require -I -S -B")
    sys.addaudithook(guard)
    print(json.dumps(derive(), indent=2))
