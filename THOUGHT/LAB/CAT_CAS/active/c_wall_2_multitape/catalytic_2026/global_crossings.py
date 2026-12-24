"""Parity measurements of a family of event traces and separated scan checks.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_crossings
CORE_TARGET: balanced_s5_pingpong and a linear-time source
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite proof replay, no full-core candidate
Research-Gate: diagnostic exact identities and order controls
CONSTRUCTION INPUTS: two private binary words, public read schedule, field masks
VERIFICATION INPUTS: immutable full head and row, histories and saved starting bit
REPRO: python3 -B global_crossings.py --check
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong


def need(ok):
    if not ok:
        raise ValueError("crossing test failed")


def row(x, y, n):
    return tuple(v for i in range(n)
                 for v in [x >> i & 1]+[y >> i & 1]*10+[x >> i & 1]*9)


def trace(bits):
    w = len(bits)
    actual = oracle_balanced_s5_pingpong(bits, w)
    state, tape, selected = 0, list(bits), 0
    for t in range(w):
        for j in range(w):
            c = j if t % 2 == 0 else w-1-j
            if t == 1 and c % 20 == 5:
                selected |= tape[c] << (c//20)
            state, tape[c] = (S5.step_rl if t % 2 else S5.step_lr)(state, tape[c])
            if t == 0 and c % 20 == 19:
                need(state == 0)
    need(actual == (state, tuple(tape)))
    return selected, bytes([state]+tape)


def census():
    truth = []
    for x, y in product(range(2), repeat=2):
        q, out = oracle_balanced_s5_pingpong(row(x, y, 1), 1)
        need(q == 0)
        truth.append(out[1:11])
    tables = list(zip(*truth))
    need(tables[4] == (0, 0, 0, 1))
    return dict(tables=tables, mixed=[i+1 for i, s in enumerate(tables) if sum(s) % 2])


def transfer(n):
    digest = sha256()
    for x, y in product(range(1 << n), repeat=2):
        selected, complete = trace(row(x, y, n))
        need(selected == x & y)
        digest.update(bytes([x, y, selected])+complete)
    return dict(blocks=n, cases=4**n, visits=4**n*(20*n)**2, digest=digest.hexdigest())


def times(a, b):
    # Polynomial basis for the field of 16 elements.
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 19
    return v


def dot(a, b):
    return (a & b).bit_count() % 2


def mask(a, u, n):
    m, v = 0, 1
    for i in range(n):
        m |= dot(u, v) << i
        v = times(v, a)
    return m


def chunk(x, y, mask_bits, n, size, seed, linear=False, damage=False):
    # Count owner switches. This reference receives a tabulated mask.
    acc, turns = seed, 0
    for i in range(0, n, size):
        count = min(size, n-i)
        buf = x >> i & ((1 << count)-1)
        turns += 1
        for j in range(count):
            a, b = buf >> j & 1, y >> (i+j) & 1
            z = a ^ b if linear else a & b
            acc ^= (mask_bits >> (i+j)) & z
        turns += int(i+size < n)
    out = acc ^ seed
    if not damage:
        acc ^= out
    return out, acc, turns


def block_check(n):
    calls = broken = 0
    for x, y, r, seed, size, linear in product(
            range(1 << n), range(1 << n), range(1 << n), (0, 1), (1, 2, n), (0, 1)):
        z = x ^ y if linear else x & y
        out, end, count = chunk(x, y, r, n, size, seed, linear)
        need((out, end, count) == (dot(r, z), seed, 2*((n+size-1)//size)-1))
        damaged = chunk(x, y, r, n, size, seed, linear, True)
        broken += damaged[1] != seed
        need((damaged[1] != seed) == bool(out))
        calls += 1
    need(broken > 0)
    return dict(n=n, calls=calls, damage_detected=broken)


def one_signal(x, y, d, a, u, n):
    # Alice sends one bit, Bob selects a coordinate and sends one bit,
    # Alice outputs a third. The extra sign can depend on x and y jointly.
    i = (a+d) % n
    first = x >> i & 1
    j = (u+first+d) % n
    second = y >> j & 1
    out = (first & second) ^ (x >> ((j+second+1) % n) & 1) ^ (d >> 1)
    extra = dot(x, y) ^ dot(d, x)
    return (first, second, out), (-1)**(out ^ extra ^ dot(mask(a, u, n), x & y))


def moments(n):
    coords = list(product(range(16), repeat=2))
    words = range(1 << n)
    masks = Counter(mask(a, u, n) for a, u in coords)
    walsh = [sum(c*(-1)**dot(v, m) for m, c in masks.items()) for v in words]
    need(walsh[0] == 256 and max(map(abs, walsh[1:])) <= 16*(n-1))
    convolution = Counter({0: 1})
    powers = {}
    for k in range(1, 5):
        temp = Counter()
        for a, c in convolution.items():
            for b, d in masks.items():
                temp[a ^ b] += c*d
        convolution = temp
        if k % 2 == 0:
            powers[k] = [sum(c for m, c in convolution.items() if m.bit_count() == h)
                         for h in range(n+1)]
            need(sum(powers[k]) == 256**k)
    totals = []
    for x, y in product(words, repeat=2):
        totals.append([sum(one_signal(x, y, d, a, u, n)[1] for a, u in coords)
                       for d in range(4)])
    return dict(n=n, counts=[masks[m] for m in words], walsh=walsh,
                weights=powers, sums=[sum(t[d]**k for t in totals)
                                     for k in (2, 4) for d in range(4)],
                best_absolute=sorted(Counter(max(map(abs, t)) for t in totals).items()))


if __name__ == '__main__':
    need(sys.argv[1:] in (['--record'], ['--check'], ['--preview']))
    data = dict(source={f.name: sha256(f.read_bytes()).hexdigest() for f in
                        (Path(__file__), CORE/'core_wall2_harness.py')},
                gadget=census(), masks=moments(5), calls=block_check(5),
                core=[transfer(n) for n in range(1, 6)])
    result = json.dumps(data, indent=2, sort_keys=True)+'\n'
    out = HERE/'global_crossings.json'
    if '--record' in sys.argv:
        with out.open('x') as f:
            f.write(result)
    if '--check' in sys.argv:
        need(out.read_text() == result)
    print(data['gadget'], data['calls'], 'cases', sum(c['cases'] for c in data['core']))
