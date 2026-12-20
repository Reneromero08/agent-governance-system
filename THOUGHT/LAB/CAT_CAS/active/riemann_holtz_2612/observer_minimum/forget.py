"""Finite checks for safe merging while a borrowed register is displaced.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forget.py
Synthetic truth tables, permutations and anonymous AND reductions.
See FORGET.md for the information model, controls and limitations.
"""
from itertools import permutations, product
from math import comb


def bits(count):
    return (count-1).bit_length()


def permutation_check():
    # Four histories with future output AND. All placements of two dirty bits.
    perms = tuple(permutations(range(4)))
    inv = {p: tuple(p.index(i) for i in range(4)) for p in perms}
    tested = compatible = 0
    for p, q, r, s in product(perms, repeat=4):
        # The fourth history has answer 1, the others have answer 0.
        states = max(1+len({inv[p][z], inv[q][z], inv[r][z]}) for z in range(4))
        assert (states == 2) == (p == q == r)
        compatible += states == 2
        tested += 1
    assert compatible == len(perms)**2
    print('permutation families, output label sufficient', tested, compatible)


def collapse(f, size):
    return sum(int(((f >> i) & 3) == 3) << (i//2) for i in range(0, size, 2))


def tree_check(n):
    # A and B are interleaved leaf vectors. A query can ask for any
    # surviving node before advancing. At termination the root was emitted.
    assert n > 0 and n & (n-1) == 0
    widths = [n >> i for i in range(n.bit_length())]
    delayed = [set() for _ in widths]
    aligned = [set() for _ in widths]
    runs = 0
    for a,b in product(range(1 << n), repeat=2):
        nodes = [a & b]
        for width in widths[:-1]:
            nodes.append(collapse(nodes[-1],width))
        for j,f in enumerate(nodes):
            delayed[j].add((f,a))
            aligned[j].add((f,f))
        for original in range(1 << n):
            stale = current = original ^ a
            previous = a
            for width,f in zip(widths,nodes):
                # Change the dirty mask before releasing the old live nodes.
                current ^= previous ^ f
                assert current ^ f == original
                assert stale ^ a == original
                # Query check against direct leaf products, no intermediate tree.
                for i in range(width):
                    block = ((1 << (n//width))-1) << (i*(n//width))
                    assert (f >> i) & 1 == int(a & b & block == block)
                previous = f
            current ^= previous
            assert current == original
            runs += 1
    print('tree dirty runs', runs)
    for j,width in enumerate(widths):
        assert len(delayed[j]) == (2**(n//width)+1)**width
        assert len(aligned[j]) == 1 << width


def sizes(n):
    for width in [n >> i for i in range(n.bit_length())]:
        stale = (2**(n//width)+1)**width
        print('nodes, delayed labels, delayed bits, aligned bits', width,stale,bits(stale),width)
    print('after root emitted',1 << n,n,0)


def read_cost(n):
    # F must be known without probes. Only restoration can reread A.
    counts = []
    for r in range(n+1):
        classes = set()
        for a,b in product(range(1 << n), repeat=2):
            f = a & b
            holes = [i for i in range(n) if not (f >> i) & 1]
            kept = sum(a & (1 << i) for i in holes[r:])
            classes.add((f,kept))
            fetched = sum(a & (1 << i) for i in holes[:r])
            assert f | kept | fetched == a
        bound = sum(comb(n,k)*2**max(0,k-r) for k in range(n+1))
        assert len(classes)==bound
        counts.append((r,bound,bits(bound)))
    print('restoration probes, labels, bits',counts)


def counterexamples():
    # Same answer and current tape, different required terminal tape.
    rows = [(0,0,0),(1,0,1)]
    assert {(a & b, d ^ a) for a,b,d in rows} == {(0,0)}
    assert len({d for _,_,d in rows}) == 2
    # Losing a distinction can cost a state without changing rounded bits.
    f = (0,0,1,2)
    mask = (0,1,0,0)
    assert len(set(f)) == 3 and len(set(zip(f,mask))) == 4
    assert bits(3) == bits(4)
    # At one fixed tape value the inverse may be ambiguous even when the
    # output is dead. A single XOR correction works for an entire class
    # exactly when its mask is constant on the class.
    for out in product(range(2), repeat=4):
        for m in product(range(2), repeat=4):
            joint = len(set(zip(out,m)))
            for z in (0,1):
                assert joint == len({(y,z^x) for y,x in zip(out,m)})
            assert (joint == len(set(out))) == all(
                out[i]!=out[j] or m[i]==m[j] for i,j in product(range(4),repeat=2))
    print('counterexamples and 256 Boolean families checked')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('assertions required')
    counterexamples()
    permutation_check()
    tree_check(4)
    sizes(8)
    read_cost(8)
