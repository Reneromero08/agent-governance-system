"""A finite classifier for XOR_j f_j(r + A_j x) = AND4(x).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, readout feasibility from one or two kernel words
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exactly five linear shifts and arbitrary binary readouts

Call obstruction(A) with four lists of four nonnegative integer columns,
starting with the least significant input bit. The zeroth shift is zero.
None means feasible. A tuple gives a forbidden kernel word or a pair of
independent words spanning an excluded plane. No truth tables are built.
"""
from itertools import permutations

# Recovered by taking all inclusion-minimal rejections in the census.
# run.py compares this list with the result of a fresh derivation.
PLANES = (
    (4388, 2099), (4388, 2188), (4388, 2189), (9288, 4388), (9560, 4388),
    (10257, 4388), (10258, 4388), (10259, 4388), (10327, 4388), (10330, 4388),
    (10333, 4388), (10373, 4388), (10374, 4388), (10375, 4388), (10376, 4388),
    (10381, 4388), (10383, 4388), (10405, 4388), (10424, 4388), (10456, 4388),
    (10461, 4388),
)


def kernel(a):
    if len(a) != 4 or any(len(t) != 4 for t in a):
        raise ValueError("expected four shifts, each with four columns")
    basis = []
    piv = {}
    for i, v in enumerate(c for t in a for c in t):
        if type(v) is not int or v < 0:
            raise ValueError("expected nonnegative integer columns")
        u = 1 << i
        while v:
            k = v.bit_length()
            if k not in piv:
                piv[k] = v, u
                break
            w, a0 = piv[k]
            v ^= w
            u ^= a0
        if not v:
            basis.append(u)
    return basis


def slots(w):
    a, b, c, d = (w >> i & 15 for i in (0, 4, 8, 12))
    return a ^ b ^ c ^ d, a, b, c, d


def circuit(t):
    active = [v for v in t if v]
    sums = {0}
    for v in active:
        sums |= {x ^ v for x in sums}
    return bool(active) and 2 * len(sums) == 1 << len(active)


def signature(u, v):
    # Name successive independent letters 1,2,4,8. The resulting string
    # records all linear relations among ten ordered vectors, modulo GL(4).
    names = {0: 0}
    code = 0
    for x in u + v:
        if x not in names:
            bit = len(names)
            names.update({y ^ x: z | bit for y, z in names.items()})
        code = 16 * code + names[x]
    return code


def build_catalog():
    keys = set()
    for a, b in PLANES:
        for x, y in permutations((a, b, a ^ b), 2):
            u, v = slots(x), slots(y)
            for p in permutations(range(5)):
                keys.add(signature(tuple(u[i] for i in p), tuple(v[i] for i in p)))
    return frozenset(keys)


CATALOG = build_catalog()


def obstruction(a):
    words = [0]
    parts = {}
    for g in kernel(a):
        new = [w ^ g for w in words]
        for w in new:
            parts[w] = slots(w)
            if circuit(parts[w]):
                return (w,)
        words.extend(new)
    if len(words) < 4:
        return None
    for x in parts:
        for y in parts:
            # Each plane has exactly three nonzero words. Visit it once.
            if x < y < x ^ y and signature(parts[x], parts[y]) in CATALOG:
                return x, y
    return None
