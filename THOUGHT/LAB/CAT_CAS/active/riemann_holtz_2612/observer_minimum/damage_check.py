"""Independent binary stabilizer census and exact logical transition counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B damage_check.py
"""
from pathlib import Path
from itertools import combinations, product
from collections import Counter
from fractions import Fraction as F
import json

assert __debug__


def basis():
    # Tabulate powers of a polynomial root. Check the entire trace form.
    powers = [1]
    for i in range(30):
        y = powers[-1]*2
        powers.append(y if y < 32 else y ^ 37)
    assert set(powers) == set(range(1, 32))
    def trace(i):
        s = 0
        for j in [1, 2, 4, 8, 16]:
            s ^= powers[i*j % 31]
        assert s in (0, 1)
        return s
    exps = [i for i in range(31) if all(trace(i*(1+j)) == (j == 1)
                                       for j in [1, 2, 4, 8, 16])]
    assert len(exps) == 5
    order = [exps[0]*j % 31 for j in [1, 2, 4, 8, 16]]
    assert set(order) == set(exps)
    assert all(trace(i+j) == (i == j) for i, j in product(order, repeat=2))
    return sorted(powers[i] for i in exps)


def rot(v, n):
    return ((v << n) | (v >> (5-n))) & 31


def dot(a, b):
    return (a & b).bit_count() % 2


def law(abc):
    # In the trace-orthonormal frame squaring is a cyclic shift.
    a, b, c = map(int, abc)
    def sym(x):
        return a*x ^ b*(rot(x, 1)^rot(x, 4)) ^ c*(rot(x, 2)^rot(x, 3))
    def phase(x):
        return a*x.bit_count()+2*b*dot(x, rot(x, 1))+2*c*dot(x, rot(x, 2))
    even = [x for x in range(32) if x.bit_count() % 2 == 0]
    for x, y in product(even, repeat=2):
        assert (phase(x)+phase(y)+2*dot(sym(x), y)-phase(x^y)) % 4 == 0
    stab = {x+(sym(x)<<5) for x in even}
    def syndrome(e):
        return tuple(dot(x, e>>5)^dot(sym(x), e) for x in (3, 5, 9, 17))
    singles = [m << i for i in range(5) for m in (1, 32, 33)]
    zero = syndrome(0)
    groups = {}
    for e in [0]+singles:
        groups.setdefault(syndrome(e), []).append(e)
    # Check the identity component and every correction branch exactly.
    overlap_ok = all(i^j in stab for vals in groups.values() for i, j in product(vals, repeat=2))
    success = []
    for e in [0]+singles:
        options = [0] if syndrome(e) == zero else groups[syndrome(e)]
        success.append(F(sum(e^j in stab for j in options), len(options)))
    rep = [(success[0]+sum(success[i:i+3]))/4 for i in (1, 4, 7, 10, 13)]
    assert len(set(rep)) == 1
    rates = {len(v) for s, v in groups.items() if s != zero}
    assert len(rates) == 1
    row = dict(ground=32//len(stab), occupied=len(groups)*2, stable=32-2*(len(groups)-1),
               fault_rate=str(rates.pop()), private=overlap_ok, replacement_fidelity=str(rep[0]))
    if not overlap_ok:
        return row
    assert len(groups) == 16
    correct = {s: v[0] for s, v in groups.items()}
    count = 0
    for i, j in combinations(singles, 2):
        if (i | (i>>5)) & (j | (j>>5)) & 31:
            continue
        assert syndrome(i^j) != zero
        assert i^j^correct[syndrome(i^j)] not in stab
        count += 1
    # For each incoming error, count logical cosets during lateral moves.
    for i in singles:
        labels = Counter()
        for j in singles:
            if i == j:
                continue
            e = i^j^correct[syndrome(i^j)]
            assert syndrome(e) == zero
            labels[min(e^s for s in stab)] += 1
        assert labels[0] == 2 and sorted(labels.values()) == [2, 4, 4, 4]
    decay = 14-(2+4-4-4)
    t = F(1, 1+decay)
    fe = (1+3*t)/4
    row.update(orthogonal_records=len(groups), coherence_tests=4*len(groups)**2,
               hot_clean=str(1/(1+len(singles)*F(1, 15))), hot_stationary_logical_units=4,
               address_ambiguity=True, double_hits=count, double_fidelity=0,
               lateral_decay=decay, lateral_fault_fidelity=str(fe),
               lateral_replacement_fidelity=str((1+3*fe)/4))
    return row


def triangle():
    # Orthogonality of the three logical alternatives for each syndrome.
    # Enumerate all translations/phases modulo the two collective checks.
    groups = {}
    for i, x, z in product(range(3), range(3), range(3)):
        if x or z:
            pairs = [(x, z) if j == i else (0, 0) for j in range(3)]
            rep = min(tuple(((a+u)%3, (b+v)%3) for a, b in pairs)
                      for u, v in product(range(3), repeat=2))
            groups.setdefault((x, z), set()).add(rep)
    sizes = list(map(len, groups.values()))
    assert sizes == [3]*8
    return dict(nonzero_sectors=len(groups), alternatives=sizes, best_unflagged_fidelity=str(F(3+8, 27)))


def main():
    saved = json.loads(Path(__file__).with_name('damage.json').read_text())
    assert saved['directions'] == basis() and saved['seeds'] == [76331, 76332]
    assert saved['triangle'] == triangle()
    assert saved['bare'] == dict(rank=15, center=0, sectors=[2]*5, multiplicity=1,
                                 off_block_norm=0, status='independent')
    cases = {f'{i:03b}': law(f'{i:03b}') for i in range(8)}
    assert cases == saved['laws']
    print('Exact census matched. Private:', [k for k, r in cases.items() if r['private']])
    print('Verified phases, syndrome classes, all two-part products and lateral rates.')


if __name__ == '__main__':
    main()
