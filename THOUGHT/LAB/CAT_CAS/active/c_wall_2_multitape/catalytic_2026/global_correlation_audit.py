"""Independent tuple replay, polynomial product and adaptive masking identities.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_correlation
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite audit of the family of proposed histories
Research-Gate: diagnostic direct identity and restriction tests
CONSTRUCTION INPUTS: input and public tuple transitions, adaptive prediction rules
VERIFICATION INPUTS: exact histories, candidate centers and stored polynomial
REPRO: python3 -B global_correlation_audit.py
"""
import json
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path


def need(test):
    if not test:
        raise ValueError("audit failure")


def run(bits):
    state, row, old = tuple(range(5)), list(bits), []
    for r in range(len(row)):
        d = r % 2
        order = range(len(row))
        for i in reversed(order) if d else order:
            b = row[i]
            old.append(b)
            if d:
                g = (0, 2, 3, 4, 1) if b else (1, 2, 0, 3, 4)
            else:
                g = (1, 0, 2, 3, 4) if b else (1, 2, 3, 4, 0)
            state = tuple(state[k] for k in g)
            u, v, w, t, z = state
            row[i] ^= ((z > t and v != 1) or w == 4) if d else ((u > v and w != 2) or t == 0)
    return tuple(old), row[i]


def audit(case):
    x = tuple(case['x'])
    y, answer = run(x)
    other = next(z for z in product([0, 1], repeat=len(x)) if run(z)[1] != answer)
    z = run(other)[0]
    need(list(other) == case['other'] and case['answer'] == answer)
    # The first column dependence must be exactly (Y-y(X))(Y-z(X)).
    coeff = {(0, 2): 1}
    for i, (u, v) in enumerate(zip(y, z)):
        coeff[i, 1] = (-u-v) % 257
        for j, b in enumerate(z):
            coeff[i+j, 0] = (coeff.get((i+j, 0), 0)+u*b) % 257
    need(sorted([i, j, c] for (i, j), c in coeff.items() if c) == case['terms'])
    need(case['first_dependence_column'] == 119+(119-len(y)+1))

    def at(bits, a):
        return sum(a**i for i, b in enumerate(bits) if b) % 257

    pairs = [(at(y, a), at(z, a)) for a in range(257)]
    labels = [v[a >= 119] for a, v in enumerate(pairs)]
    matches = [sum(v[k] == l for l, v in zip(labels, pairs)) for k in (0, 1)]
    need(matches == case['votes'] and matches[0] < matches[1])
    need([tuple(r['bits']) for r in case['roots']] == sorted([y, z]))
    for r in case['roots']:
        bits = tuple(r['bits'])
        need(r['validated'] == (answer if bits == y else None))
        for key, mult in [('center', 1), ('repeated', 2)]:
            k, a, b, j = r[key]
            need((k, j) == (mult, mult-1) and b == at(bits, a))
            need(pairs[a][0] != pairs[a][1])
    return tuple(x)


def masking():
    # Adaptive signed responses, all descriptions, masks and inputs.
    # Masked simulation has no access to bits under the mask.
    n, q, h = 7, 3, 2
    masks = list(combinations(range(n), h))
    seen = {}
    calls = 0
    for x in product((0, 1), repeat=n):
        for d, a in product(range(4), range(n)):
            def ask(hidden):
                if a in hidden:
                    return 0
                b = (a+1+x[a]) % n
                if b in hidden:
                    return 0
                c = (a+3+2*x[b]+x[a]) % n
                if c in hidden:
                    return 0
                return (-1)**(x[a]+x[c]+(d & x[b])+(d >> 1))
            total = 0
            for hidden in masks:
                public = tuple(v if i not in hidden else None for i, v in enumerate(x))
                v = ask(hidden)
                need(seen.setdefault((public, d, a), v) == v)
                total += v
                calls += 1
            need(total == ask(())*comb(n-q, h))
    # Unpadded early stopping destroys the shared mask factor.
    need(comb(n-1, h) != comb(n-q, h))
    return calls


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    data = json.loads((here/'global_correlation.json').read_text())
    for f in [here/'global_correlation.py', here.parent/'moonshot_core/core_wall2_harness.py']:
        need(sha256(f.read_bytes()).hexdigest() == data['source'][f.name])
    rows = [audit(c) for c in data['cases']]
    need(rows == [x for w in range(2, 6) for x in
                  ((0,)*w, tuple(i % 2 for i in range(w)), (0,)*(w-1)+(1,))])
    for b in range(512):
        dot = sum((-1)**((b & y).bit_count()) for y in range(512))
        need(dot == 512*int(b == 0))
    print(len(rows), 'cases', len(set(rows)), 'unique inputs', masking(), 'masked checks')
