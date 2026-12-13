"""Finite public calibrations with receiver side information and a private edge.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from random import Random


def parity(mask, value):
    return (value & mask).bit_count() & 1


def draw(width, seed, kind="regular"):
    r = Random(seed)
    common = r.getrandbits(width)
    # For each potential private edge, the shared signal is a random
    # affine subspace. The generators need not be independent.
    fibers = []
    for _ in range(2 if kind=="easy" else 3):
        center = common if kind=="impossible" else r.getrandbits(width)
        basis = [r.getrandbits(width) for _ in range(width//2-2)]
        fibers.append([center,basis])
    return dict(width=width, fibers=fibers)


def values(space):
    center,basis = space
    result = [center]
    for direction in basis:
        result += [x ^ direction for x in result]
    return sorted(set(result))


def outcomes(mask, fiber):
    center,basis = fiber
    if any(parity(mask,z) for z in basis):
        return (0,1)
    return (parity(mask,center),)


def edge(i):
    return ((0,1),(1,2),(2,0))[i]


def batch():
    for n in (8,16,24,40,64):
        for kind, count, offset in [("regular",64,0),("easy",8,100),("impossible",8,200)]:
            for i in range(count):
                yield kind,draw(n,279810000+n*1000+offset+i,kind)
