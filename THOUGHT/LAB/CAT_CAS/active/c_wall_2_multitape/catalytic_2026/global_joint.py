"""Local implication witnesses and an adaptive projection counterexample.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_joint
CORE_TARGET: balanced_s5_pingpong and a uniform multitape transform
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: symbolic transfer and dense proof fixtures only
Research-Gate: diagnostic joint assertion transfer and adaptive projection tests
CONSTRUCTION INPUTS: public S5 maps, field degrees, input rows and public coset order
VERIFICATION INPUTS: immutable outputs, projection census, saved accumulator seeds
REPRO: python3 -B global_joint.py --check
"""
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong
STEP = S5.step_lr, S5.step_rl
L = 13
Q = range(120)


def need(ok):
    if not ok:
        raise AssertionError('joint transfer failed')


def turns(d):
    prev, cur = STEP[d], STEP[1-d]
    inv = [{prev(p, v)[0]: (p, prev(p, v)[1]) for p in Q} for v in range(2)]
    need(all(len(t) == 120 for t in inv))
    need(len({prev(p, v) for p in Q for v in (0, 1)}) == 240)
    active = {0}
    for _ in range(L):
        active = {prev(h, v)[0] for h in active for v in (0, 1)}
    need(len(active) == 120)
    for a, b in product(range(2), repeat=2):
        need(len({(prev(p, a)[1], prev(prev(p, a)[0], b)[1]) for p in Q}) == 4)
    # The two-step relation holds for both input values at any fixed head.
    for p, x in product(Q, range(2)):
        old = prev(p, x)[1]
        pairs = {cur(h, old) for h in Q}
        need(len(pairs) == 120 and len({v for h, v in pairs}) == 2)
        need({h for h, v in pairs} == set(Q))
    tests, digest, minimum = 0, sha256(), 120
    for i, c, a, b in product(range(L+1), range(2), range(2), range(2)):
        word = [0]*max(0, i-1)+([c] if i else [])+[a, b]
        counts = [[0]*4 for _ in range(i+L+2)]
        for p in Q:
            h = p
            y = []
            for bit in word:
                h, out = inv[bit][h]
                y.append(out)
            h = p
            z = []
            for k in range(len(counts)+1):
                h, v = cur(h, y[k] if i <= k <= i+1 else 0)
                z.append(v)
            for j, hist in enumerate(counts):
                hist[2*z[j]+z[j+1]] += 1
        for hist in counts:
            need(min(hist) > 0 and sum(hist) == 120)
            minimum = min(minimum, *hist)
            digest.update(bytes(hist))
            tests += 1
    return dict(cases=tests, least=minimum, digest=digest.hexdigest())


def core(w):
    cases = []
    for x in ((0,)*w, (1,)*w, tuple(i % 2 for i in range(w)), (0,)*(w-1)+(1,)):
        q, row = 0, list(x)
        for t in range(w):
            for j in range(w):
                pos = w-1-j if t % 2 else j
                q, row[pos] = STEP[t % 2](q, row[pos])
        need(oracle_balanced_s5_pingpong(x, w) == (q, tuple(row)))
        cases.append([q, ''.join(map(str, row))])
    return cases


def rem(x, p):
    while x and x.bit_length() >= p.bit_length():
        x ^= p << (x.bit_length()-p.bit_length())
    return x


def mul(a, b, p):
    x = 0
    while b:
        if b & 1:
            x ^= a
        b >>= 1
        a <<= 1
    return rem(x, p)


def field(m):
    for p in range((1 << m)+1, 1 << (m+1), 2):
        a = 2
        for _ in range(m//2):
            a = mul(a, a, p)
            u, v = p, a ^ 2
            while v:
                u, v = v, rem(u, v)
            if u != 1:
                break
        else:
            return p
    raise ArithmeticError("no irreducible")


def power(x, k, p):
    out = 1
    for _ in range(k):
        out = mul(out, x, p)
    return out


def inverse(x, p):
    need(x != 0)
    return power(x, (1 << (p.bit_length()-1))-2, p)


def subspace(i, a, p):
    if i == 0:
        return a
    v = subspace(i-1, a, p)
    return mul(v, v ^ subspace(i-1, 1 << (i-1), p), p)


def transform(v, base, p, backwards=False):
    # Dense recursion checks the butterflies. See report for sequential scheduling.
    h = len(v)//2
    if not h:
        return list(v)
    i = h.bit_length()-1
    left, right = v[:h], v[h:]
    alpha, beta = subspace(i, base, p), subspace(i, base ^ h, p)
    if backwards:
        a = transform(left, base, p, True)
        b = transform(right, base ^ h, p, True)
        inv = inverse(alpha ^ beta, p)
        high = [mul(u ^ z, inv, p) for u, z in zip(a, b)]
        return [u ^ mul(alpha, z, p) for u, z in zip(a, high)]+high
    def half(c):
        return [u ^ mul(c, z, p) for u, z in zip(left, right)]
    return transform(half(alpha), base, p)+transform(half(beta), base ^ h, p)


def full_rank(points, p):
    # Eliminate the mixed evaluation matrix.
    n = len(points)
    rows = [[power(a, j, p) for j in range(n)] for a in points]
    for j in range(n):
        k = next((k for k in range(j, n) if rows[k][j]), None)
        if k is None:
            return False
        rows[j], rows[k] = rows[k], rows[j]
        inv = inverse(rows[j][j], p)
        for k in range(j+1, n):
            factor = mul(rows[k][j], inv, p)
            rows[k] = [b ^ mul(factor, a, p) for a, b in zip(rows[j], rows[k])]
    return True


def term(v, i, target, p, n):
    # v is one datum of a row on a disjoint earlier coset.
    a, b = 1, 1
    for j in range(n):
        if j != i % n:
            z = i-i % n+j
            a = mul(a, target ^ z, p)
            b = mul(b, i ^ z, p)
    return mul(v, mul(a, inverse(b, p), p), p)


def family(n):
    m = 2*(n.bit_length()-1)+1
    p = field(m)
    # Exhaust n-subsets of the first two cosets. Other transitions
    # are checked separately against direct interpolation.
    tests = 0
    if n <= 8:
        for points in combinations(range(2*n), n):
            need(full_rank(points, p))
            tests += 1
    adds = [[(13*i+7*t+3*i*t+1) % (1 << m) for i in range(n)] for t in range(n+1)]
    v = adds[0]
    rows = [v]
    for t in range(n):
        coeff = transform(v, t*n, p, True)
        nxt = transform(coeff, (t+1)*n, p)
        v = [z ^ d for z, d in zip(nxt, adds[t+1])]
        rows.append(v)
    plain = adds[0][0]
    for offset in adds[1:]:
        plain ^= offset[0]
    control = [0]*n
    for offset in adds:
        control = [a ^ b for a, b in zip(control, offset)]
    need(control[0] == plain)
    damaged = 0
    for seed in (0, 1):
        bit = seed
        for t in range(n):
            for j, z in enumerate(adds[t]):
                bit ^= term(z, t*n+j, n*n, p, n) & 1
        bit ^= adds[n][0] & 1
        answer = bit ^ seed
        need(answer == (v[0] & 1))
        damaged += int(bit != seed)
        bit ^= answer
        need(bit == seed)
    need(damaged == 2*(v[0] & 1))
    return dict(n=n, modulus=p, mixed=tests, rows=rows, unmixed=plain, missed_return=damaged)


if __name__ == '__main__':
    need(sys.argv[1:] in (['--preview'], ['--record'], ['--check']))
    data = dict(source={f.name: sha256(f.read_bytes()).hexdigest() for f in
                        (Path(__file__), CORE/'core_wall2_harness.py')},
                turns=[turns(d) for d in range(2)],
                core={w: core(w) for w in (70, 71)},
                transform=[family(n) for n in (2, 4, 8, 16)])
    record = json.dumps(data, indent=2, sort_keys=True)+'\n'
    path = HERE/'global_joint.json'
    if '--record' in sys.argv:
        with path.open('x') as f:
            f.write(record)
    if '--check' in sys.argv:
        need(path.read_text() == record)
    print(data['turns'], [(r['n'], r['modulus'], r['mixed'], r['rows'][-1][0])
                          for r in data['transform']])
