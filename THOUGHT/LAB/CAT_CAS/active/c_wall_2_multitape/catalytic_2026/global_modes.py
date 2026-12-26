"""Exact small audits of the signed computation, including all masks.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_modes
CORE_TARGET: general multitape simulation and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite transform audit and a core obstruction
Research-Gate: diagnostic signed contributions and restoration only
CONSTRUCTION INPUTS: ordered Boolean gates, public constants, output coordinate
VERIFICATION INPUTS: exhaustive perturbed executions and immutable oracle
REPRO: python3 -B -W error global_modes.py --check
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
import core_wall2_harness as core


def check(ok):
    if not ok:
        raise AssertionError("signed computation audit")


def dot(a, b):
    return (a & b).bit_count() & 1


def gate(fanin, table):
    # Truth table -> multilinear coefficients, in order of subset masks.
    values = [(table >> j) & 1 for j in range(1 << fanin)]
    for i in range(fanin):
        for j in range(1 << fanin):
            if j & (1 << i):
                values[j] ^= values[j ^ (1 << i)]
    linear = sum(values[1 << i] << i for i in range(fanin))
    pairs = tuple((i, j) for i, j in combinations(range(fanin), 2)
                  if values[(1 << i)+(1 << j)])
    return values[0], linear, pairs, (fanin == 3 and values[7])


def four(a, b):
    c, u, g, _ = gate(2, a)
    d, v, h, triple = gate(3, b)
    rows = [(0, ()), (0, ()), (u, g)]
    if triple:
        rows.append((0, ((0, 1),)))
        h += ((2, 3),)
    rows.append((v, h))
    return tuple(rows), (c << 2) | (d << (len(rows)-1))


def five(mask):
    rows = ((0, ()),)*3+((7, tuple(combinations(range(3), 2))),
                         (mask, tuple(combinations(range(4), 2))))
    return rows


def direct(rows, const, errors=0):
    n = len(rows)
    v = 0
    for i, (linear, pairs) in enumerate(rows):
        w = v ^ (errors >> n)
        bit = ((const ^ errors) >> i) & 1
        bit ^= dot(linear, v)
        for left, right in pairs:
            bit ^= (v >> left) & (w >> right) & 1
        v |= bit << i
    return 1-2*bit


def transform(rows):
    # Walsh transform by butterflies, indexed by errors, never guessed values.
    a = [direct(rows, 0, noise) for noise in range(1 << (2*len(rows)))]
    step = 1
    while step < len(a):
        for i in range(0, len(a), 2*step):
            for j in range(i, i+step):
                a[j], a[j+step] = a[j]+a[j+step], a[j]-a[j+step]
        step *= 2
    return {i: c for i, c in enumerate(a) if c}


def generate(rows, point):
    n = len(rows)
    x, y = point & ((1 << n)-1), point >> n
    lam = 1 << (n-1)
    mu = 0
    for i in range(n-1, -1, -1):
        if lam & (1 << i):
            linear, pairs = rows[i]
            lam ^= linear
            for j, k in pairs:
                lam ^= ((y >> k) & 1) << j
                bit = ((x >> j) & 1) << k
                lam ^= bit
                mu ^= bit
    return lam | (mu << n)


def rank_and_weight(rows, label, point):
    n = len(rows)
    lam, mu = label & ((1 << n)-1), label >> n
    matrix = [0]*n
    d = (1 << (n-1)) ^ lam ^ mu
    for i, (linear, pairs) in enumerate(rows):
        if lam >> i & 1:
            d ^= linear
            for j, k in pairs:
                matrix[j] ^= 1 << k
    transpose = 0
    for j, row in enumerate(matrix):
        check(dot(row, point >> n) == (d >> j & 1))
        if point >> j & 1:
            transpose ^= row
    check(transpose == mu)
    basis = {}
    for row in matrix:
        while row:
            p = row.bit_length()
            if p not in basis:
                basis[p] = row
                break
            row ^= basis[p]
    rank = len(basis)
    return rank, (1-2*dot(mu, point >> n)) << (2*n-rank)


def rem(u, v):
    while u.bit_length() >= v.bit_length():
        u ^= v << (u.bit_length()-v.bit_length())
    return u


def modulus(k):
    for f in range(1 << k, 2 << k):
        if all(rem(f, trial) for trial in range(2, 2 << (k//2))):
            return f
    raise AssertionError("field")


def sample(length, h, *, force_field=False):
    if h == 0:
        return {0}
    k = ((length-1)*((1 << (2*h))-1)).bit_length()
    if k >= length and not force_field:
        return set(range(1 << length))
    f = modulus(k)
    out = set()
    for a in range(1 << k):
        powers = [1]
        for _ in range(length-1):
            value = 0
            for i in range(k):
                if a >> i & 1:
                    value ^= powers[-1] << i
            powers.append(rem(value, f))
        for b in range(1 << k):
            out.add(sum(dot(b, p) << i for i, p in enumerate(powers)))
    return out


def geometry():
    # At four coordinates k=4. Exercise the power construction even
    # though the search would use its full-length identity fallback.
    pts = sample(4, 1, force_field=True)
    for i, j in product(range(16), repeat=2):
        def image(vectors):
            return {(dot(i, v), dot(j, v)) for v in vectors}
        check(image(pts) == image(range(16)))
    return {(n, h): sample(2*n, h) for n in (4, 5) for h in range(n+1)}


def audit(rows, points):
    n = len(rows)
    exact = transform(rows)
    count = Counter()
    labels = {}
    for point in range(1 << (2*n)):
        label = generate(rows, point)
        count[label] += 1
        if label not in labels:
            labels[label] = rank_and_weight(rows, label, point)
    scale = 1 << (2*n)
    check({i: w for i, (_, w) in labels.items()} == exact)
    check(all(count[i]*scale == w*w for i, w in exact.items()))
    check(sum(w*w for w in exact.values()) == scale*scale)
    high = max(h for h, w in labels.values())
    for limit in range(high+1):
        generated = {generate(rows, p) for p in points[n, limit]}
        admitted = {i for i in generated if labels[i][0] <= limit}
        check(admitted == {i for i in labels if labels[i][0] <= limit})
        check((sum(exact[i]**2 for i in admitted) == scale**2) == (limit == high))
    return high, exact


def census():
    points = geometry()
    counts = Counter()
    wrong_abs = missed = unsigned = 0
    total = 0
    # The constant bits change only the sign of each coefficient.
    for a, b in product(range(16), range(256)):
        rows, c = four(a, b)
        high, exact = audit(rows, points)
        scale = 1 << (2*len(rows))
        counts[high] += 1
        for x in range(4):
            expected = 1-2*((b >> (x+4*((a >> x) & 1))) & 1)
            weights = [v*(1-2*dot(key, x ^ c)) for key, v in exact.items()]
            check(sum(weights) == expected*scale == direct(rows, x ^ c)*scale)
            wrong_abs += sum(map(abs, weights)) != expected*scale
            unsigned += sum(map(abs, weights)) > scale
            if high:
                partial = sum(v for v in weights if abs(v) > scale >> high)
                missed += partial != expected*scale
            total += 1
    dense = Counter()
    for mask in range(16):
        rows = five(mask)
        high, exact = audit(rows, points)
        dense[high] += 1
        for x in range(8):
            check(sum(v*(1-2*dot(key, x)) for key, v in exact.items()) ==
                  direct(rows, x) << 10)
    check(missed and wrong_abs and unsigned)
    return dict(circuit_inputs=total, max_rank=counts, dense_rank=dense,
                wrong_magnitude_or_sign=wrong_abs, needs_cancellation=unsigned,
                highest_rank_omission_errors=missed,
                sampler_distinct_points={f"{n}_{h}": len(v) for (n, h), v in points.items()})


def shared():
    # Two multiplications with independent or shared right wires.
    result = []
    for common in (False, True):
        rows = ((0, ()),)*4 + ((0, ((0, 2), (1, 2 if common else 3))),)
        exact = transform(rows)
        check(len(exact) == (4 if common else 16))
        check(sum(exact.values()) == 1024)
        check(sum(v*v for v in exact.values())+next(iter(exact.values()))**2 > 1024**2)
        result.append(len(exact))
    return result


def accumulator():
    cases = omitted = 0
    for n in (1, 2, 3):
        D = 1 << n
        modulus_sum = 4*D
        for x, y in product(range(D), repeat=2):
            def contribution(i):
                a, b = divmod(i, D)
                return 1-2*(dot(a, x) ^ dot(b, y) ^ dot(a, b))
            for seed in range(8):
                value = seed
                for i in range(D*D):
                    value = (value+contribution(i)) % modulus_sum
                out = (value-seed) % modulus_sum
                check(out == ((1-2*dot(x, y))*D) % modulus_sum)
                omitted += value != seed
                for i in reversed(range(D*D)):
                    value = (value-contribution(i)) % modulus_sum
                check(value == seed)
                cases += 1
    return dict(restored=cases, skipped_inverse_failed=omitted)


def s5_word_test():
    g = core.S5
    a = g.index[(1, 0, 2, 3, 4)]
    b = g.index[(2, 3, 0, 1, 4)]
    c = g.mul[g.mul[a][b]][g.mul[a][b]]
    out = []
    for direction, control_a, control_b in ((0, "xxxxx", "00001X1X0"),
                                             (1, "0x0x0x", "01X11x0")):
        rules = (g.step_lr, g.step_rl)[direction]
        flip = (g.nlL, g.nlR)[direction]
        # Also covers a left step followed by a right suffix and vice versa.
        check(len({tuple(flip[g.mul[q][s]] for q in range(120))
                   for s in range(120)}) == 120)
        letters = [rules(g.id_elem, i)[0] for i in (0, 1)]

        def word(q, form, x):
            for sym in form:
                q = rules(q, {"0": 0, "1": 1, "x": x, "X": 1-x}[sym])[0]
            return q
        for q in range(120):
            for s, p in ((control_a, a), (control_b, b)):
                check(word(q, s, 0) == q and word(q, s, 1) == g.mul[q][p])
            for x, y in product(range(2), repeat=2):
                h = q
                for _ in range(2):
                    h = word(word(h, control_a, x), control_b, y)
                check(h == (g.mul[q][c] if x*y else q))
        check(g.mul[c][c] == g.id_elem and flip[0] != flip[c])
        reachable = {0}
        for _ in range(13):
            reachable = {rules(q, x)[0] for q in reachable for x in (0, 1)}
        check(len(reachable) == 120)
        weight = [sum(flip[g.mul[p][g.mul[letters[0]][s]]] ^
                      flip[g.mul[p][g.mul[letters[1]][s]]] for p in range(120))
                  for s in range(120)]
        check(min(weight) > 0)
        out.append(dict(A=control_a, B=control_b, block=2*(len(control_a)+len(control_b)),
                        contrast=[min(weight), max(weight)], first_flip=[flip[0], flip[c]]))
    return out


def dual_witness(bits, choices):
    g = core.S5
    width = len(bits)
    total = width*width
    last_flip = g.nlR if width % 2 == 0 else g.nlL
    # One value per active column of B. Choose the first unit with
    # nonzero contrast only at the final step, zero at every other.
    slope = list(last_flip)
    true_constant = 0
    for t in range(total-1, -1, -1):
        rules = g.step_rl if t//width % 2 else g.step_lr
        maps = [rules(0, i)[0] for i in (0, 1)]
        prev = [[slope[g.mul[p][a]] for p in range(120)] for a in maps]
        check(prev[0] != prev[1])
        if t == total-1:
            index = next(j for j in range(120) if prev[0][j] != prev[1][j])
            check(prev[0][index] ^ prev[1][index])
            true_constant = choices[t]
        slope = prev[choices[t]]
    return slope[g.id_elem] ^ true_constant


def s5_panel():
    g = core.S5
    rng = Random(20261207)
    runs = []
    for width in (8, 16, 32, 64, 128, 17, 33):
        if width in (17, 33):
            cases = [[i % 2 for i in range(width)], [0]*(width-1)+[1]]
        else:
            cases = [[rng.randint(0, 1) for _ in range(width)] for _ in range(2)]
        for bits in cases:
            head, row, letters = 0, bits[:], []
            for s in range(width):
                step = g.step_rl if s % 2 else g.step_lr
                for i in range(width):
                    pos = width-1-i if s % 2 else i
                    letters.append(row[pos])
                    head, row[pos] = step(head, row[pos])
            check((head, tuple(row)) == core.oracle_balanced_s5_pingpong(bits, width))
            check(dual_witness(bits, letters) == row[pos])
            runs.append([width, len(letters), row[pos]])
    return runs


def main():
    receipt = dict(census=census(), shared_pairs=shared(), loan=accumulator(),
                   s5_words=s5_word_test(), s5_panel=s5_panel(),
                   core_sha256=sha256((CORE/"core_wall2_harness.py").read_bytes()).hexdigest())
    text = json.dumps(receipt, indent=2, sort_keys=True)+"\n"
    if sys.argv[1:] == ["--check"]:
        check((HERE/"global_modes.json").read_text() == text)
        print("PASS full signed spectra, generator fibres, returns and S5")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
