"""Blind physical constructors. Only the public task and individual paid replies leave.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from hashlib import sha256
from itertools import permutations,product
from random import Random

ROOTS = (1,1j,-1,-1j)
P = list(permutations(range(4)))
ORDER = list(permutations(range(3)))
WORDS = 48


def bench(plates,assembly=None):
    # Use complex products and actual conjugation. No student interpreter.
    first,last = plates
    def box(i,j):
        return last[ROOTS.index(ROOTS[i]*ROOTS[first[j]])]
    if assembly is None:
        return bytes(box(i,j) for i in range(4) for j in range(4))
    permutation,mirror,turn,right = assembly
    a,b,c = permutation
    def run(t):
        z = ROOTS[box(t[a],t[b])]
        q = ROOTS.index((z.conjugate() if mirror else z)*ROOTS[turn])
        return box(t[c],q) if right else box(q,t[c])
    return bytes(run(t) for t in product(range(4),repeat=3))


def hidden(seed,n=WORDS):
    # Random unique devices. Filter only duplicates and the teaching split.
    r = Random(seed)
    plates = [(q,s) for q in P if not q[0] for s in P]
    r.shuffle(plates)
    plates = [f for f in plates if sha256(bench(f)).hexdigest()!=
              "e5bbcb48bfc9751319cadb5d58353fefc4caa9dafdc528fadd6517d4c588c220"]
    seen = set()
    for f in plates[:n]:
        available = list(product(ORDER,(0,1),range(4),(0,1)))
        r.shuffle(available)
        for h in available:
            b = bench(f,h)
            if (sha256(b).digest()[0]>=128 and b not in seen and sha256(b).hexdigest()!=
                    "f6fc7f90cbfb9301f5b26eafc922b52d40999bb002b40e78fc3c096bd1d50c1e"):
                seen.add(b)
                yield bench(f),b
                break
        else:
            raise ValueError("insufficient transfer laws")


def public(seed,words=None):
    # Reversible bit mixing of 16 physical inputs with a random translation.
    # The two independently sourced domain families use the same eight sockets.
    rng = Random(seed)
    first = words is None
    if first:
        words = rng.sample(range(1<<16),40)
    w = list(words)
    rng.shuffle(w)
    flip = rng.getrandbits(16)
    moves = [rng.sample(range(16),2) for _ in range(160)]
    def present(z):
        z ^= flip
        for i,j in moves:
            z ^= ((z>>i)&1)<<j
        return [(z>>k)&3 for k in range(0,16,2)]
    X = list(map(present,w))
    assert len(set(map(tuple,X)))==len(X)
    return dict(sites=X,base=[x[:2] for x in X] if first else X,
                arity=2 if first else 3,rotate=not first,
                distance=1 if first else 3,limit=5 if first else 6)


def sufficient(task):
    return dict(task,base=task["sites"],rotate=False,distance=1)


def index(row,wire):
    x = 0
    for j in wire:
        x = x*4+row[j]
    return x
