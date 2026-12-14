"""An independent calculation via signed basis vectors and surviving symmetries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B survivors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, characterize the memory of unresolved sign changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: uniform signed frames and fixed conjugation lists
"""
from collections import Counter
from itertools import combinations,permutations,product
from sys import argv
from archive import HERE,check,emit,load,digest,open_record,source,ident
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

LAW = '60190a7aed82426034b1b59444933524a572fbc60d19b52ed2a44a6fb4b55407'
PREVIOUS = '4c56c9ee210bb6cdc504d90883ffd38ddb359572411e4d452327eda571386741'
G = [tuple(j*s for j,s in zip(p,sg)) for p in permutations(range(1,5))
     for sg in product((1,-1),repeat=4)]
UNIVERSE = (1<<len(G))-1


def columns(rows):
    # Image of each positive basis vector from signed row notation.
    out = [0]*len(rows)
    for i,j in enumerate(rows):
        out[abs(j)-1] = i+1 if j>0 else -i-1
    return tuple(out)


def apply(cols,v):
    return cols[v-1] if v>0 else -cols[-v-1]


def multiply(a,b):
    return tuple(apply(a,x) for x in b)


def literal(queries):
    cells = {}
    for m in G:
        # The rows of an orthogonal matrix are the columns of its inverse.
        key = tuple(multiply(m,multiply(columns(q),columns(m))) for q in queries)
        tally = cells.setdefault(key,[0,0])
        tally[int(m[0]*m[1]>0)] += 1
    return [[list(k),n] for k,n in sorted(Counter(tuple(x) for x in cells.values()).items())]


def indices(s):
    while s:
        bit = s&-s
        yield bit.bit_length()-1
        s ^= bit


def maximal(values):
    return tuple(sorted(i for i in values if not any(i!=j and i&j==i for j in values)))


def tag(rows):
    index = {}
    return [index.setdefault(x,len(index)) for x in rows]


def calculate(data,old):
    matrices = [columns(m) for m in G]
    comm = [sum(1<<j for j,x in enumerate(matrices) if multiply(y,x)==multiply(x,y))
            for y in matrices]
    bad = sum(1<<i for i,h in enumerate(G) if
              {abs(h[0]),abs(h[1])}!={1,2} or h[0]*h[1]<0)
    # Independent truth test: a relative transformation changes the desired
    # vote on at least one input frame.
    votes = [f[0]*f[1]>0 for f in G]
    changed = sum(1<<i for i,h in enumerate(matrices)
                  if any((u[0]*u[1]>0)!=v for m,v in zip(matrices,votes,strict=True)
                         for u in [columns(multiply(h,m))]))
    check(bad==changed,'Vote criterion failed')
    hs = [int(z['stabilizer'],16) for z in old['closed']]
    tabs = {h:i for i,h in enumerate(hs)}
    reached,front = {UNIVERSE},[UNIVERSE]
    while front:
        prev = front.pop()
        for a in set(comm):
            if prev&a not in reached:
                reached.add(prev&a)
                front.append(prev&a)
    check(set(hs)==reached,'Different closure')
    def antichain(h):
        return maximal({comm[i] for i in indices(h&bad)})
    keys = [antichain(h) for h in hs]
    masks = [sum(1<<i for i,c in enumerate(comm) if c&bad&h) for h in hs]
    expect = data['machines']['resolved']['code']
    check(tag(keys)==tag(masks)==expect,'Different minimal sufficient states')
    # Filtering the maximal survivors must agree on every transition.
    for h,codes in zip(hs,keys,strict=True):
        for j,c in enumerate(comm):
            check(tuple(x for x in codes if x>>j&1)==keys[tabs[h&c]],'Incorrect transition')
    example = data['example']
    a,b,c = (tuple(example[key]) for key in ('first','alternative','next'))
    out = [literal(q) for q in ((a,),(b,),(c,),(a,c),(b,c))]
    check(out[0]==out[1]==[[[16,16],12]] and
          all(x*y==0 for (x,y),_ in out[3]) and all(x==y for (x,y),_ in out[4]),
          'Literal counterexample failed')
    print('direct',out,flush=True)
    # A restricted menu can make a one-step test insufficient. Find a
    # two-action menu with equal one-step predictions and unlike joint ones.
    example2 = None
    for left,right in combinations(sorted(set(comm)),2):
        x,y = tabs[left],tabs[right]
        if not keys[x] or not keys[y] or masks[x]==masks[y]:
            continue
        same = UNIVERSE^(masks[x]^masks[y])
        choices = list(indices(same&masks[x]))
        for i in choices:
            u,v = tabs[left&comm[i]],tabs[right&comm[i]]
            extra = (masks[u]^masks[v])&same&masks[x]
            if extra:
                j = next(indices(extra))
                example2 = dict(histories=[G[comm.index(z)] for z in (left,right)],
                                next=[G[i],G[j]],remaining=[bool(left&bad&comm[i]&comm[j]),
                                                            bool(right&bad&comm[i]&comm[j])])
                break
        if example2:
            break
    if example2:
        for q,live in zip(example2['histories'],example2['remaining'],strict=True):
            f,g = example2['next']
            def uncertain(plan):
                return any(x*y for (x,y),_ in literal(plan))
            check(all(uncertain(plan) for plan in ((q,),(q,f),(q,g))) and
                  uncertain((q,f,g))==live,'Restricted witness failed')
    print('bad',bad.bit_count(),'maximal',len(set(keys)),max(map(len,keys)),
          'restricted',example2,flush=True)
    return dict(maximal=[[hex(x) for x in row] for row in keys],bad=hex(bad),ready=ident(masks),
                checks=len(hs)*len(comm),literal=out,restricted=example2)


def main(mode):
    trial = load('futures.holo',PREVIOUS)
    old = open_record((HERE.parent/'testing_the_second_question/adaptive.holo').read_bytes(),
                      trial['archive'],'compass.adaptive_tetrahedron.v1')
    outcome = calculate(trial['evidence'],old)
    path = HERE/'Survivors.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==2 and
          verify_repair_preserves_lock(skeleton,src)[0] and not verify_repair_preserves_lock(
          skeleton,src.replace('ok g a \u2192 ok h a','ok h a \u2192 ok g a'))[0],'Lock')
    report = proof(path,['Survivors.step','Survivors.dominance'])
    check(report['sha256']==LAW and report['status']=='lean_kernel_verified','Lean')
    emit('survivors.holo',mode,dict(law=report,lock=lock,old=PREVIOUS,answer=outcome,
                                    source=source('survivors.py')))


if __name__=='__main__':
    main(argv[1])
