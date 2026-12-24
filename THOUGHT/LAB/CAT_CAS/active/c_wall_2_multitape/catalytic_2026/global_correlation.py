"""Reference arithmetic for the conditional coded history reduction.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_correlation
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: dense proof check, no full-core candidate
Research-Gate: diagnostic binary prediction transfer and failure controls
CONSTRUCTION INPUTS: binary response callable, p, length, input, public transition maps
VERIFICATION INPUTS: oracle histories, votes, exact output and bit snapshots
REPRO: python3 -B global_correlation.py --check
"""
from hashlib import sha256
from itertools import product
from math import comb
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'moonshot_core'
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong

P, TARGET = 257, 119
L = 1 << P.bit_length()
STEP = (S5.step_lr, S5.step_rl)


def require(test):
    if not test:
        raise ValueError("failed correlation check")


def event(w, i):
    sweep, c = divmod(i, w)
    return sweep % 2, (w-1-c if sweep % 2 else c)


def fixture(x):
    row, q, reads = list(x), S5.id_elem, []
    for i in range(len(x)**2):
        d, c = event(len(x), i)
        reads.append(row[c])
        q, row[c] = STEP[d](q, row[c])
    require((q, tuple(row)) == oracle_balanced_s5_pingpong(x, len(x)))
    return tuple(reads), row[c]


def check(x, read):
    # One column per pass. An indexed candidate suffices.
    w = len(x)
    for j, bit in enumerate(x):
        q = S5.id_elem
        for i in range(w*w):
            d, c = event(w, i)
            b = read(i)
            if b not in (0, 1) or (c == j and b != bit):
                return None
            q, out = STEP[d](q, b)
            if c == j:
                bit = out
    return out


def val(coeff, a):
    v = 0
    for b in reversed(coeff):
        v = (a*v+b) % P
    return v


def parity(v, y):
    return (v & y).bit_count() % 2


def response(labels, a, y, seed, damage=False):
    # Fixture only. XOR each selected digit into a borrowed accumulator.
    bit = seed
    for j in range(P.bit_length()):
        bit ^= (labels[a] & y) >> j & 1
    answer = bit ^ seed
    for j in reversed(range(P.bit_length())):
        bit ^= (labels[a] & y) >> j & 1
    return answer, bit ^ int(damage)


def recover_points(ask):
    # Dense Walsh transform. The theorem recomputes one dot product at a time.
    points = []
    for a in range(P):
        row = [1-2*ask(a, y) for y in range(L)]
        step = 1
        while step < L:
            for i in range(0, L, 2*step):
                for k in range(i, i+step):
                    u, v = row[k], row[k+step]
                    row[k], row[k+step] = u+v, u-v
            step *= 2
        points.extend((a, v) for v in range(P) if 4*row[v] >= L)
    return points


def interpolate(points, m):
    # First dependent column. Dense elimination is a reference only.
    basis = {}
    terms = [(i, j) for j in range((TARGET-1)//(m-1)+1)
             for i in range(TARGET-(m-1)*j)]
    require(len(terms) > len(points))
    for k, (i, j) in enumerate(terms):
        v = [pow(a, i, P)*pow(b, j, P) % P for a, b in points] + [0]*k + [1]
        for r in range(len(points)):
            if v[r] == 0:
                continue
            if r not in basis:
                scale = pow(v[r], -1, P)
                basis[r] = [u*scale % P for u in v]
                break
            factor = v[r]
            for h, u in enumerate(basis[r]):
                v[h] = (v[h]-factor*u) % P
        else:
            return {t: s for t, s in zip(terms, v[len(points):]) if s}
    raise ValueError("missing dependence")


def evaluate(q, a, b):
    return sum(c*pow(a, i, P)*pow(b, j, P) for (i, j), c in q.items()) % P


def diff(q):
    return {(i, j-1): (j*c) % P for (i, j), c in q.items() if j}


def square(q):
    result = {}
    for (i, j), c in q.items():
        for (r, s), v in q.items():
            t = i+r, j+s
            result[t] = (result.get(t, 0)+c*v) % P
    return {k: v for k, v in result.items() if v}


def diagonal(q, a, b, m):
    # H(zt,t)/t = D, t H_t(zt,t) = N. Dense solve D*R=N.
    den, num = {}, {}
    for (i, j), c in q.items():
        for u in range(min(m, i+1)):
            v = c*comb(i, u)*pow(a, i-u, P)
            for h in range(j+1):
                f = v*comb(j, h)*pow(b, j-h, P)
                t = u+h-1
                den[u, t] = (den.get((u, t), 0)+f) % P
                num[u, t+1] = (num.get((u, t+1), 0)+h*f) % P
    require(den.get((0, -1), 0) == 0)
    inv = pow(den.pop((0, 0)), -1, P)
    terms = [(i, j, v) for (i, j), v in den.items() if v and j < m]
    r = {}
    for i in range(m):
        for j in range(m):
            r[i, j] = inv*(num.get((i, j), 0)-sum(
                v*r[i-u, j-h] for u, h, v in terms if i >= u and j >= h)) % P
    seq = [b]+[r[i, i] for i in range(1, m)]
    return tuple(sum(seq[i]*comb(i, k)*pow(-a, i-k, P)
                     for i in range(k, m)) % P for k in range(m))


def roots(q, m):
    # Exhaust a center. Stop when certified multiplicities cover the Y degree.
    degree = max(j for i, j in q)
    require(max(i+(m-1)*j for i, j in q) < P)
    found = {}
    for a in range(P):
        f = q
        for j in range(degree):
            g = diff(f)
            for b in range(P):
                if evaluate(f, a, b) or not evaluate(g, a, b):
                    continue
                v = diagonal(f, a, b, m)
                if v in found:
                    continue
                mult, cur = 0, q
                while cur and all(evaluate(cur, t, val(v, t)) == 0 for t in range(P)):
                    mult += 1
                    cur = diff(cur)
                if mult:
                    found[v] = (mult, a, b, j)
            f = g
        if sum(info[0] for info in found.values()) == degree:
            break
    return found


def case(x):
    w = len(x)
    real, ans = fixture(x)
    for other in product(range(2), repeat=w):
        alt, wrong = fixture(other)
        if wrong != ans:
            break
    require(wrong != ans)
    labels = [val(real if a < TARGET else alt, a) for a in range(P)]
    matches = sum(v == val(real, a) for a, v in enumerate(labels))
    votes = sum(v == val(alt, a) for a, v in enumerate(labels))
    require(votes > matches)
    for seed in (0, 1):
        def ask(a, y):
            bit, end = response(labels, a, y, seed)
            require(end == seed)
            return bit
        points = recover_points(ask)
        require(points == list(enumerate(labels)))
        require(response(labels, 0, 0, seed, True)[1] != seed)
    q = interpolate(points, w*w)
    require(all(evaluate(q, a, b) == 0 for a, b in points))
    require(q.get((0, 2)) == 1 and max(j for i, j in q) == 2)
    candidates = roots(q, w*w)
    verdicts = {v: check(x, v.__getitem__) for v in candidates}
    require(set(verdicts) == {real, alt})
    require(verdicts[real] == ans and verdicts[alt] is None)
    repeated = roots(square(q), w*w)
    require(set(repeated) == set(candidates) and
            all(k == 2 and j == 1 for k, a, b, j in repeated.values()))
    absent = interpolate([(a, val(alt, a)) for a in range(P)], w*w)
    missing = roots(absent, w*w)
    require(set(missing) == {alt} and all(check(x, v.__getitem__) is None for v in missing))
    return dict(x=x, other=other, answer=ans, votes=[matches, votes],
                first_dependence_column=2*TARGET-w*w+1, roots=[dict(bits=v, center=candidates[v],
                repeated=repeated[v], validated=verdicts[v]) for v in sorted(candidates)],
                terms=sorted((i, j, c) for (i, j), c in q.items()))


def main():
    require(sys.argv[1:] in (['--preview'], ['--record'], ['--check']))
    cases = [case(x) for w in range(2, 6) for x in
             ((0,)*w, tuple(i % 2 for i in range(w)), (0,)*(w-1)+(1,))]
    # A correct raw prefix carries no evidence for its last bit.
    require(sum(i == 0 for i in [0]*99+[1]) == 99)
    data = dict(cases=cases, p=P, masks=L, target=TARGET, seeds=[0, 1],
                response_calls=2*len(cases)*P*L, source={
                    f.name: sha256(f.read_bytes()).hexdigest()
                    for f in (Path(__file__), CORE/'core_wall2_harness.py')})
    out = HERE/'global_correlation.json'
    record = json.dumps(data, indent=2, sort_keys=True)+'\n'
    if '--record' in sys.argv:
        with out.open('x') as f:
            f.write(record)
    if '--check' in sys.argv:
        require(out.read_text() == record)
    print(len(cases), 'cases', data['response_calls'], 'responses', [r['votes'] for r in cases])


if __name__ == '__main__':
    main()
