"""New OP56 controls with a shuffled sparse parity backbone and dense dependencies.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: separate exact fallback cost from the local search on regular sparse inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: planted SAT readout
CARRIER: catalytic_tape
GEOMETRY: 220 parity rows covering 1980 occupied words
TAPE-NATIVE LOOP: guest derives every equation from raw clauses and checks each restored word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/walsh_search.py
HARDWARE DEPENDENCY: none
"""

from collections import Counter
import random

from flip_cases import raw,reduce_rows,require,fixture,packet

EXTRA={"cold":(656,1),"r96":(96,6000),"r320":(320,6000),"r656":(656,6000)}
ALL=("parity","planted","wide","walk","small","plain","limit","repeated",*EXTRA)


def backbone(rng,n,rows):
    """Take two shuffled permutations plus the identity, dropping n-rows triples.

    Reject only self collisions, duplicate triples and dependent equations.
    Generation is blind to solver output, walks and timings.
    """
    vertices=list(range(n))
    for _ in range(10000):
        b,c=vertices[:],vertices[:]
        rng.shuffle(b)
        rng.shuffle(c)
        if any(i==b[i] or i==c[i] or b[i]==c[i] for i in range(rows)):
            continue
        triples=[tuple(sorted((i,b[i],c[i]))) for i in range(rows)]
        if len(set(triples))!=rows:
            continue
        if reduce_rows([(*t,0) for t in triples],n)==(rows,False):
            require(max(Counter(v for t in triples for v in t).values())<=3,"Degree")
            return triples
    raise ValueError("No full rank triple set")


def regular(seed,m,limit,k=12):
    rng=random.Random(seed)
    n=220+k
    triples=backbone(rng,n,220)
    solution=rng.getrandbits(n)

    def assignment(v):
        return sum(((solution>>a)&1)<<i for i,a in enumerate(v))

    clauses=[]
    for t in triples:
        p=assignment(t).bit_count()&1
        for f in range(8):
            if f.bit_count()%2!=p:
                literals=[(a,(f>>i)&1) for i,a in enumerate(t)]
                rng.shuffle(literals)
                v,sign=zip(*literals)
                clauses.append((*v,sign[0]+2*sign[1]+4*sign[2]))
    for _ in range(m):
        v=rng.sample(range(n),3)
        clauses.append((*v,assignment(v)^rng.randrange(1,8)))
    rng.shuffle(clauses)
    require(all(assignment(row[:3])!=row[3] for row in clauses),"Unplanted")
    return raw(seed,n,clauses,limit)


def make(name,seed):
    data=regular(seed,*EXTRA[name]) if name in EXTRA else fixture(seed,name)
    return packet(56,data,seed^0x7a5619,name+str(seed))


def boundaries():
    # Zero through thirteen free variables, including the strategy boundary.
    for k in range(14):
        seed=0x56de1200+k
        for length in (31,32,33):
            yield f"free{k}_m{length}",regular(seed,length,16,k)
    # Guaranteed restarts and a 4096-entry no-solution scan, with repeats.
    base=regular(128,30,6000)
    yield "restart12",raw(128,232,[(1,1,1,0),(1,1,1,7)]+list_rows(base),6000)


def list_rows(data):
    import struct
    return list(struct.iter_unpack("4B",data[20:]))
