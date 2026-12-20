"""Verify copied messages, not just agreement on the shared experiences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_reference.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an executable decision without identifying the entire frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite noiseless observers with shared late symbols, no hardware claim
"""
from collections import Counter
from itertools import combinations, permutations, product
from random import Random
from check_invention import fixture
from instrument import calibrate, invent, deploy
from reference import landmarks, maps, move, realize, transport

if not __debug__:
    raise SystemExit('Assertions required')
V = range(8)
ALL = tuple(permutations(V))


def audit_group(kind, handles, cols):
    # Different derivation. Permute all vertices, then test the full relation.
    if kind=='cuts':
        def key(v):
            return min(v,255-v)
        allowed = {key(q) for q in cols}
        return {p for p in ALL if all(key(sum(((q>>i)&1)<<p[i] for i in V))
                                     in allowed for q in cols)}
    edges = {(i,j) for i in V for j in V
             if sum(a!=b for a,b in zip(handles[i],handles[j])) in
             ((1,) if kind=='cube' else (1,3))}
    return {p for p in ALL if all((p[i],p[j]) in edges for i,j in edges)}


def all_minima(group):
    # Fixed anchors leave orbits. All unions of whole orbits are legal codes.
    minima = {}
    for k in range(9):
        for subset in combinations(V,k):
            keep = [p for p in group if all(p[i]==i for i in subset)]
            blocks = {sum(1<<v for v in {p[i] for p in keep}) for i in V}
            masks = [0]
            for part in blocks:
                masks += [m|part for m in masks]
            for m in masks:
                minima.setdefault(m,k)
    assert len(minima)==256
    return minima


def frame(kind,coords,cols):
    def color(i,j):
        if kind=='cube':
            return sum(x!=y for x,y in zip(coords[i],coords[j]))==1
        if kind=='distance':
            return sum(((c>>i)^(c>>j))&1 for c in cols)
        return 0
    return [[color(i,j) for j in V] for i in V],cols if kind=='cuts' else ()


def execute(program,cols,i,y):
    log = []
    def probe(j):
        assert len(log)<2 and 0<=j<len(cols)
        log.append(j)
        return (cols[j]>>i)&1
    def late():
        assert len(log)==2
        log.append(y)
        return y
    result = deploy(program,probe,late)
    assert len(log)==3
    return result


def check(kind):
    rows,cols,_,handles = fixture()
    sender = invent(calibrate(rows),cols)[3]
    root,arms,decoder = sender
    def bit(i):
        j,rule = arms[(cols[root]>>i)&1]
        return rule[(cols[j]>>i)&1]
    code = tuple(map(bit,V))
    # Change every address convention before matching.
    r = Random(910501)
    ren = r.sample(list(V),8)
    local = [handles[ren.index(i)] for i in V]
    bank = [sum((((q>>i)&1)^flip)<<ren[i] for i in V)
            for q,flip in zip(r.sample(cols,6),(1,0,1,1,0,1))]
    left,right = frame(kind,handles,cols),frame(kind,local,bank)
    group = maps(left,left)
    candidates = maps(left,right)
    assert set(group)==audit_group(kind,handles,cols)
    assert set(candidates)=={tuple(ren[v] for v in p) for p in group}
    minima = all_minima(group)
    for m,k in minima.items():
        assert len(landmarks(tuple((m>>i)&1 for i in V),group))==k
    keys = landmarks(code,group)
    full = landmarks(tuple(V),group)
    assert transport(code,candidates,[]) is None
    single = [i for i in V if transport(code,group,[(i,i)]) is not None]
    residual = [p for p in group if all(p[i]==i for i in keys)]
    # Post-test corollary: characterize the complete reusable message family.
    shells = {frozenset(p[i] for p in residual) for i in V}
    radial = {frozenset(i for i in V if sum(a!=b for a,b in
              zip(handles[i],handles[keys[0]]))==d) for d in range(4)}
    assert shells==radial
    transferable = 0
    for message in product((0,1),repeat=8):
        constant = all(len({message[i] for i in orbit})==1 for orbit in shells)
        recovered = transport(message,residual,[])
        assert (recovered==message) if constant else (recovered is None)
        transferable += constant
    print('Reusable messages',transferable,'orbit sizes',sorted(map(len,shells)))
    # Negative control swaps the physical pairing without changing either frame.
    opposite = tuple(handles.index(tuple(1-v for v in h)) for h in handles)
    assert opposite in group and all(code[i]!=code[opposite[i]] for i in V)
    compiled = {}
    def receive(p,wrong=False):
        responses = [(i,p[opposite[i] if wrong else i]) for i in keys]
        learned = transport(code,candidates,responses)
        assert learned is not None
        if learned not in compiled:
            compiled[learned] = realize(learned,bank,decoder)
            assert compiled[learned] is not None
        return compiled[learned]
    def replies(program,probes):
        return [[execute(program,probes,i,y) for y in range(len(decoder))] for i in V]
    target = replies(sender,cols)
    raw = move(code,candidates[0])
    unseen = raw_hits = 0
    scores = set()
    for p in candidates:
        honest = replies(receive(p),bank)
        broken = replies(receive(p,True),bank)
        true = false = 0
        for i in V:
            if i not in keys:
                unseen += 1
                raw_hits += int(raw[p[i]]==code[i])
            assert honest[p[i]]==target[i]
            assert all(a!=b for a,b in zip(broken[p[i]],target[i]))
            true += sum(cell[a] for cell,a in zip(rows[i],honest[p[i]]))
            false += sum(cell[a] for cell,a in zip(rows[i],broken[p[i]]))
        scores.add((true,false))
    assert raw_hits*2==unseen and scores=={(36,12)}
    print(kind,'maps',len(group),'chosen',[handles[i] for i in keys],
          'valid singles',len(single),'remaining',len(residual),'full',len(full),
          'unseen',unseen,'raw',raw_hits,'distinct codes',len(compiled),
          'all minima',sorted(Counter(minima.values()).items()))


if __name__=='__main__':
    for mode in ('cube','cuts','distance'):
        check(mode)
