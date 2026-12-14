"""Build the joint code and pairwise obstruction on a second group.

FRAME: bridge
CONSTRUCTION INPUTS: D16 group law and vote function specified by the public task
VERIFICATION INPUTS: independent group product, exhaustive histories and owner verifier
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
"""
from collections import defaultdict
from itertools import combinations
from evidence import check


def table():
    # Index 16*s+r. Conjugating (x,y) by (a,b) sends x to
    # (-1)^b*x + (1-(-1)^y)*a modulo 16, retaining y.
    frames = range(32)
    def read(f,p):
        return (p//16)*16+((1-2*(f//16))*(p%16)+2*(p//16)*(f%16))%16
    def vote(f):
        return ((f//4)%2)^(f//16)
    wins = {}
    send = {}
    cells = []
    for p in frames:
        blocks = defaultdict(list)
        for f in frames:
            blocks[read(f,p)].append(f)
        def clean_pair(q):
            return all(vote(f)==vote(g) or read(f,q)!=read(g,q)
                       for block in blocks.values() for f,g in combinations(block,2))
        mask = tuple(q for q in frames if clean_pair(q))
        for r,fs in sorted(blocks.items()):
            s = tuple(fs)
            if s not in wins:
                cells.append(s)
            check(wins.setdefault(s,mask)==mask,'Need a first action tag')
            send[p,r] = cells.index(s)

    def clean(s,mask):
        return all(read(f,q)!=read(g,q)
                   for f,g in combinations(s,2) if vote(f)!=vote(g) for q in mask)
    # Same rule as make_codes. Only merge equal action masks and unions
    # which still decode exactly on every probe in that mask.
    upper = defaultdict(list)
    for i,s in enumerate(cells):
        for group in upper[wins[s]]:
            if all(clean(set(s)|set(cells[j]),wins[s]) for j in group):
                group.append(i)
                break
        else:
            upper[wins[s]].append([i])
    buckets = [g for v in upper.values() for g in v]
    near = []
    for i,s in enumerate(cells):
        near.append({j for j,t in enumerate(cells) if i!=j and
                     (clean(set(s)|set(t),wins[s]) or clean(set(s)|set(t),wins[t]))})
    packing = []
    pool = set(range(len(cells)))
    while pool:
        i = min(pool,key=lambda j:(len(near[j]&pool),j))
        packing.append(i)
        pool -= near[i]|{i}
    return dict(upper=buckets,lower=packing,cells=cells,
                send=[[p,r,i] for (p,r),i in send.items()],
                wins=[wins[s] for s in cells],
                replies=[[read(f,p) for p in frames] for f in frames],
                votes=[vote(f) for f in frames])


def verify(data,library):
    # Cross-check the entire certificate via the suite author's product.
    frames,_,votes,read,resolves = library._d16_history_info()
    check(data['votes']==votes and data['replies']==read,'Different D16 convention')
    cells = [set(c) for c in data['cells']]
    wins = [set(g) for g in data['wins']]
    actions = range(len(frames))
    history = {(p,r):i for p,r,i in data['send']}
    check(len(history)==len(data['send'])==158 and len(cells)==len(wins)==67 and
          len(set(map(frozenset,cells)))==67,'History count')
    domain = set()
    for p in actions:
        mask = {q for q in actions if resolves(p,q)}
        for r in {row[p] for row in read}:
            i = history[p,r]
            check(cells[i]=={f for f in actions if read[f][p]==r}
                  and wins[i]==mask,'Wrong cell or routing')
            domain.add((p,r))
    check(set(history)==domain and set(history.values())==set(range(67)),'Missing case')

    def conflicts(s,q):
        left = {read[f][q] for f in s if not votes[f]}
        right = {read[f][q] for f in s if votes[f]}
        return bool(left&right)

    witnesses = []
    lower = data['lower']
    check(len(set(lower))==len(lower) and set(lower)<=set(history.values()),'Bad packing')
    for i,j in combinations(lower,2):
        s = cells[i]|cells[j]
        bad = {q for q in actions if conflicts(s,q)}
        p,q = min(wins[i]&bad),min(wins[j]&bad)
        if p==q:
            q = min(bad-{p})
        check({p,q}<=bad and p!=q and wins[i]&{p,q} and wins[j]&{p,q},'No common menu')
        witnesses.append([i,j,p,q])

    upper = data['upper']
    check(sorted(i for g in upper for i in g)==list(range(67)),'Bad cover')
    for group in upper:
        mask = wins[group[0]]
        union = set().union(*(cells[i] for i in group))
        check(all(wins[i]==mask for i in group) and
              all(not conflicts(union,q) for q in mask),'Bad merged decoder')
    check(32<len(lower)<=len(upper)<=64,'Width gap')
    return witnesses
