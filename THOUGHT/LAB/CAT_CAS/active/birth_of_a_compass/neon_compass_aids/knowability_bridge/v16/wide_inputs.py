"""Reproducible S641 fixtures. No solution enters the generator.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: generate full-size signed triples with measurable incidence and fanout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/check_wide.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import itertools
import numpy as np


def triples(n,mode,seed):
    rng=np.random.default_rng(seed)
    if mode=="mixed":
        if n%6:
            raise ValueError("Mixed fixture")
        # Two independent covers plus half of a third, then one extra
        # random quarter. All variables occur at least twice.
        rows=np.concatenate([rng.permutation(n) for _ in range(2)]+
            [rng.permutation(n)[:n//2],rng.permutation(n)[:3*(n//12)]]).reshape(-1,3)
    elif mode=="high_cube":
        if n%3 or n<9:
            raise ValueError("Contradiction fixture")
        rows=np.concatenate([rng.permutation(n-3) for _ in range(2)]).reshape(-1,3)
    else:
        degree={"double":2,"triple":3,"six":6,"limit":3,"beyond":3}[mode]
        if degree*n%3:
            raise ValueError("Regular fixture")
        # A nonmultiple of three can have a clause across two covers.
        # Resample if either join has a repeated variable.
        for attempt in range(16):
            rows=np.concatenate([rng.permutation(n) for _ in range(degree)]).reshape(-1,3)
            if n%3==0 or all(len(set(rows[h*n//3]))==3 for h in range(1,degree)):
                break
        else:
            raise ValueError("Repeated join")
        if mode in ("limit","beyond"):
            # A degree-three pair becoming degrees two and four adds six
            # to the directed bound. Use disjoint rows from the first cover.
            for i in range(3 if mode=="limit" else 4):
                rows[i,0]=rows[8+i,0]
    rows=(rows+1)*rng.choice([-1,1],size=rows.shape)
    if mode=="high_cube":
        high=np.array(list(itertools.product((-1,1),repeat=3)))*np.arange(n-2,n+1)
        rows=np.concatenate((rows,high))
        rng.shuffle(rows)
    return rows.astype("<i4",order="C")


def connected(n,rows):
    # Contract whole clauses, then shortcut paths until labels stabilize.
    # A label can propagate only along an actual edge. At termination
    # all three endpoints of every input clause have the same label.
    row=np.abs(rows)-1
    label=np.arange(n,dtype=np.int32)
    while True:
        prev=label.copy()
        targets=prev[row]
        low=targets.min(axis=1)
        for j in range(3):
            np.minimum.at(label,targets[:,j],low)
        while True:
            short=label[label]
            if np.array_equal(short,label):
                break
            label=short
        if np.array_equal(prev,label):
            break
    sizes=np.bincount(label,minlength=n)
    degrees=np.bincount(row.ravel(),minlength=n)
    return dict(components=int(np.count_nonzero(sizes)),largest=int(sizes.max()),
                active=int(np.count_nonzero(degrees)),histogram=np.bincount(degrees).tolist())
