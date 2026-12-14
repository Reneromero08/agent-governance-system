"""Held-out population construction, disjoint from the development stream.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from itertools import combinations
from random import Random


def catalog():
    # Different families and larger devices. No private benchmark generator.
    for n in (24,48,96,128):
        yield 'pairs',n,[()]+list(combinations(range(n),2))
        # Cyclic intervals have many partially nested and overlapping sets.
        yield 'arcs',n,[()]+[tuple((i+j)%n for j in range(span))
                              for span in (1,3,7,11) for i in range(n)]
    for n in range(4,10):
        yield 'exact',n,[()]+list(combinations(range(n),2))


def layouts():
    for label,n,rows in catalog():
        rng = Random(185437+47*n+len(rows))
        rng.shuffle(rows)
        t = [[int(j in r) for r in rows] for j in range(n)]
        rng.shuffle(t)
        size = len(rows)
        d = (size-1).bit_length()+2
        null = rows.index(())
        active,second = rng.sample([i for i in range(size) if i!=null],2)
        # Known histogram only. The frequency vector is independent of the live row.
        flat = [1]*size
        mix = [5]*size
        mix[null] = size-1
        def frequent(i):
            return [size-1 if j==i else 1 for j in range(size)]
        pair = flat.copy()
        pair[active] = pair[second] = (size-2)//2
        hist = dict(flat=flat,sixth=mix,empty=frequent(null),active=frequent(active),two=pair)
        yield label,n,t,d,hist
