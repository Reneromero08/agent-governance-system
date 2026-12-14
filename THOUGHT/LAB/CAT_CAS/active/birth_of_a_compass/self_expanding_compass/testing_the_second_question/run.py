"""Check each possible next probe on every reachable posterior cell.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, locate the exact confidence boundary under adaptive acquisition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed permutations with uniform frames and complete conjugation replies
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"learning_the_hidden_sources"))
from apparatus import check, digest, parcel, open_record
from ledger import pack
from CAT_CAS.active.birth_of_a_compass.discovery_law.independent import group, inverse, replies
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton, verify_repair_preserves_lock

from itertools import permutations, product
from collections import Counter
G = [tuple(a*b for a,b in zip(p,s)) for p in permutations(range(1,5)) for s in product((1,-1),repeat=4)]
ids = {g:i for i,g in enumerate(G)}
def compose(a,b):
    return tuple(b[x-1] if x>0 else -b[-1-x] for x in a)
mul = [[ids[compose(a,b)] for b in G] for a in G]
N = len(G)
full = (1<<N)-1
positive = sum(1<<i for i,m in enumerate(G) if m[0]*m[1]>0)
def members(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length()-1
        mask -= b
def cells(h):
    unknown = full
    group = tuple(members(h))
    while unknown:
        m = (unknown & -unknown).bit_length()-1
        cell = sum(1<<mul[j][m] for j in group)
        yield cell
        check(cell & unknown == cell and cell >> m & 1, 'Invalid coset')
        unknown ^= cell
zc = [sum(1<<j for j in range(N) if mul[i][j]==mul[j][i]) for i in range(N)]
distinct = list(dict.fromkeys(zc))
level = {full}
depth = {full:0}
while level:
    level = {z&h for h in level for z in distinct if z&h not in depth}
    depth.update({k:max(depth.values())+1 for k in level})
def score(s):
    n = s.bit_count()
    yes = (s&positive).bit_count()
    win = max(yes,n-yes)
    check(2*win==n or 3*win==2*n or 4*win==3*n or win==n,'New confidence level')
    return (n*int(3*win>=2*n),n*int(4*win>=3*n),n*int(win==n))
def profile(g):
    return tuple(map(sum,zip(*(score(s) for s in cells(g)))))

def gap(p):
    u,v,w = p
    return u-v-3*w


def membership(blocks):
    rows = [0]*N
    for b in blocks:
        for m in members(b):
            check(rows[m]==0, 'Overlapping cells')
            rows[m] = b
    check(all(rows),'Incomplete partition')
    return tuple(rows)


def literal():
    # The independent Lab implementation uses explicit replies, no centralizers.
    check(tuple(group(4))==tuple(G),'Frame convention')
    backs = list(map(inverse,G))
    for a in G:
        bins = {}
        for m,y in enumerate(replies(a,G,backs)):
            bins[y] = bins.get(y,0) | (1<<m)
        yield membership(bins.values())


def distribution(hist):
    return [[list(p),n] for p,n in sorted(hist.items())]


def enumerate_laws():
    partitions = {h:tuple(cells(h)) for h in depth}
    lookup = {h:membership(p) for h,p in partitions.items()}
    direct = list(literal())
    check(len(direct)==N and all(lookup[h]==row for h,row in zip(zc,direct,strict=True)),
          'Literal replies disagree')
    profiles = {h:profile(h) for h in depth}
    one = Counter(profiles[h] for h in zc)
    pair = Counter(profiles[h&z] for h in zc for z in zc)
    vertices = {(0,0,0),(384,96,96),(384,384,0),(384,384,384)}
    check(vertices <= set(one) and set(one)==set(pair)==set(profiles.values()) and
          all(gap(p)<=0 for p in one),'Hull changed')
    charges = Counter()
    transitions = []
    # For all ordered probe choices, test literal membership at each frame.
    # Then test the local inequality only once per distinct refinement.
    for h,blocks in partitions.items():
        for z,d in zip(zc,direct,strict=True):
            child = lookup[h&z]
            check(all(x&y==t for x,y,t in zip(lookup[h],d,child,strict=True)),
                  'False closure')
        for t in sorted({h&z for z in zc if h&z!=h}):
            for c in blocks:
                pieces = [x for x in partitions[t] if x&c]
                check(sum(pieces)==c and len(pieces)>1,'Bad split')
                parent = gap(score(c))
                total = sum(gap(score(x)) for x in pieces)
                check(total<=parent,'Adaptive escape')
                charges[parent-total] += 1
                transitions.append([hex(c),hex(t),parent,total])
    # Leave one ambiguous reply to a first probe unsplit. Pick exactly
    # one other reply on which to buy a fully resolving second probe.
    solved = next(i for i,z in enumerate(zc) if profiles[z]==(N,N,N))
    candidates = []
    for i,h in enumerate(zc):
        if profiles[h]!=(0,0,0):
            continue
        c = partitions[h][0]
        final = [x for x in partitions[h] if x!=c]+[s for s in partitions[h&zc[solved]] if s&c]
        pr = tuple(map(sum,zip(*(score(x) for x in final))))
        if pr not in one:
            candidates.append((c.bit_count(),i,solved,pr))
    size,i,j,extra = min(candidates)
    # Forgetting is outside the allowed refinement operation. Pool WHOLE
    # unanimous public cells into triples of cells of equal size with 2:1 votes.
    perfect = next(z for z in zc if profiles[z]==(N,N,N) and len(partitions[z])%6==0)
    pos = [s for s in partitions[perfect] if s&positive]
    neg = [s for s in partitions[perfect] if not s&positive]
    k = len(pos)//3
    bags = [a|b|c for left,right in ((pos,neg),(neg,pos)) for a,b,c in
            zip(left[:k],left[k:2*k],right[2*k:],strict=True)]
    membership(bags)
    pooled = tuple(map(sum,zip(*(score(b) for b in bags))))
    check(pooled==(384,0,0),'Coarsening control')
    stats = dict(frames=N,first=distribution(one),pairs=distribution(pair),
                 depths=sorted([a,n] for a,n in Counter(depth.values()).items()),
                 cells=sum(map(len,partitions.values())),
                 strict_checks=len(transitions),strict_equal=charges[0],
                 tested_cells_times_routes=N*sum(map(len,partitions.values())),
                 literal_frame_checks=N*N*len(depth),
                 adaptive=dict(size=size,first=G[i],second=G[j],if_reply=G[i],profile=extra),
                 pooled=dict(route=G[zc.index(perfect)],bins=len(bags),profile=pooled))
    return dict(stats=stats,slack=sorted([d,n] for d,n in charges.items()),
                refinement_sha256=digest(pack(transitions)),
                closed=[dict(stabilizer=hex(h),profile=profiles[h],depth=d,
                             cells=[hex(c) for c in partitions[h]]) for h,d in depth.items()])


def main(mode):
    check(mode in ('record','check'),'Use check or record')
    src = HERE/'Adaptive.lean'
    law = "c7ad30f3db449e9e005ea651b51ede4ceda265f70025a52ee315e4f801c83466"
    skeleton,lock = extract_locked_skeleton(src.read_text())
    check(skeleton.count("PROOF_SLOT:")==3 and digest(src.read_bytes())==law and
          verify_repair_preserves_lock(skeleton,src.read_text())[0],'Proof changed')
    theorem = proof(src,["Adaptive.sumBound","Adaptive.adaptive","Adaptive.facet"])
    check(theorem["sha256"]==law and theorem["status"]=="lean_kernel_verified",'Unverified theorem')
    data = enumerate_laws()
    print(data['stats'])
    data.update(lock=lock,lean=theorem,reader=digest(Path(__file__).read_bytes()),
                literal=digest((HERE.parents[1]/"discovery_law/independent.py").read_bytes()))
    kind = "compass.adaptive_tetrahedron.v1"
    raw = parcel(kind,json.loads(pack(data)),"check_all_refinements")
    path = HERE/'adaptive.holo'
    if mode=='record' and not path.exists():
        with path.open('xb') as out:
            out.write(raw)
    check(raw==path.read_bytes() and pack(open_record(raw,digest(raw),kind))==pack(data),
          'Restoration failure')
    print(path.name,digest(raw),len(raw))


if __name__=="__main__":
    main(*sys.argv[1:])
