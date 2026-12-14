"""Apply the recovered clauses to public group histories without an old codebook.

FRAME: bridge
CONSTRUCTION INPUTS: group response law, target function and cold memory comparator
VERIFICATION INPUTS: independent routing sets, exact decoder check, owner evaluations after packing
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from collections import defaultdict
from itertools import product,combinations
from random import Random
from evidence import ident,check
from merge_language import permit


def dihedral(n):
    # Fresh nonconstant votes on the quotient by the center. Both
    # response and label names may vary independently of the history.
    rng = Random(812770+n)
    names = list(range(2*n))
    rng.shuffle(names)
    target = [0,1]*(n//2)
    rng.shuffle(target)
    labels = [target[(f%n)%(n//2)+(f//n)*(n//2)] for f in names]
    def read(f,p):
        r,s = f%n,f//n
        x,y = p%n,p//n
        return (2*r*y+(1-2*s)*x)%n+n*y
    replies = [[read(f,p) for p in names] for f in names]
    return labels,replies


def response_law(votes,rows):
    n = len(rows)
    check(all(len(row)==n for row in rows) and set(votes)=={0,1},'Malformed domain')
    columns = []
    coincide = [[0]*n for _ in range(n)]
    for q in range(n):
        column = defaultdict(list)
        for f,row in enumerate(rows):
            column[row[q]].append(f)
        for bucket in column.values():
            for f,g in product(bucket,repeat=2):
                coincide[f][g] |= 1<<q
        columns.append(column)
    flags = []
    balanced = set()
    full = (1<<n)-1
    for p,column in enumerate(columns):
        useful = full
        for cell in column.values():
            for f,g in combinations(cell,2):
                if votes[f]!=votes[g]:
                    useful &= ~coincide[f][g]
        if all(2*sum(votes[f] for f in cell)==len(cell) for cell in column.values()):
            balanced.add(p)
        flags.append(useful)
    return columns,coincide,flags,balanced


def compile_pairs(code):
    # Specialize the learned program to the group interface, where
    # receiver context, tag and nuisance are constant. Establish that
    # the route index is legal before using it to accelerate grouping.
    table = {}
    for active,other,eqx,eqy,eqa in product(range(2),repeat=5):
        a = (0,active,0,0,0,0,0)
        b = (1-eqa,other,1-eqx,1-eqy,0,0,0)
        veto = not permit(code,[a],[b])
        if not eqa:
            check(not veto,'Cross-action rule needs a different index')
        else:
            table[active,other,eqx,eqy] = veto
            if active!=other:
                check(veto,'Different action sets may be compatible')
    return table


def construct(votes,rows,law,table,scope):
    n = len(votes)
    columns,coincide,flags,balanced = law
    actions = sorted(balanced) if scope=='balanced' else range(n)
    universe = (1<<n)-1
    # For every frame pair, tabulate exactly which choices in each
    # activation state would cause the learned veto to fire.
    denied = []
    for u in (0,1):
        def fail(i,j):
            same = coincide[i][j]
            label = int(votes[i]==votes[j])
            return ((same if table[u,u,1,label] else 0) |
                    (universe^same if table[u,u,0,label] else 0))
        denied.append([[fail(f,g) for g in range(n)] for f in range(n)])
    blocked = {}
    index = {}
    entries = []
    for p in actions:
        for r,fs in sorted(columns[p].items()):
            key = (flags[p],tuple(fs))
            entries.append((p,r,index.setdefault(key,len(index))))
    groups = []
    by_action = defaultdict(list)
    assignment = []
    work = 0
    for mask,fs in index:
        support = excluded = 0
        for f in fs:
            support |= 1<<f
            if (mask,f) not in blocked:
                off,on = denied[0][f],denied[1][f]
                blocked[mask,f] = sum(1<<g for g in range(n)
                    if on[g]&mask or off[g]&(universe^mask))
            excluded |= blocked[mask,f]
        check(not support&excluded,'Single history incompatible')
        for j in by_action[mask]:
            work += 1
            if not groups[j][1]&excluded:
                groups[j][1] |= support
                break
        else:
            j = len(groups)
            groups.append([mask,support])
            by_action[mask].append(j)
        assignment.append(j)
    enc = {(p,r):assignment[k] for p,r,k in entries}
    check(len(enc)==len(entries),'Duplicate key')
    book = [[p,r,m] for (p,r),m in enc.items()]
    counts = dict(input_pairs=n*n,histories=len(entries),identities=len(index),
                  distinct=len({fs for _,fs in index}),useful=len(by_action),
                  messages=len(groups),bits=(len(groups)-1).bit_length(),
                  attempts=work,cached_pairs=n*len(blocked),book=ident([book,groups]))
    return enc,groups,counts


def verify(votes,rows,enc,groups,scope,resolves=None):
    # Rebuild public possibilities from raw columns. No compiled veto,
    # learned labels, old codebook or packed membership table is used.
    n = len(rows)
    actual = [set() for _ in groups]
    offered = [set() for _ in groups]
    possible = set()
    for p in range(n):
        column = defaultdict(list)
        for f,row in enumerate(rows):
            column[row[p]].append(f)
        if scope=='balanced' and any(2*sum(votes[f] for f in fs)!=len(fs) for fs in column.values()):
            continue
        if resolves is None:
            def clean(q):
                decoder = {}
                for f,row in enumerate(rows):
                    if decoder.setdefault((row[p],row[q]),votes[f])!=votes[f]:
                        return False
                return True
            allowed = {q for q in range(n) if clean(q)}
        else:
            allowed = {q for q in range(n) if resolves(p,q)}
        for r,fs in column.items():
            possible.add((p,r))
            idx = enc[p,r]
            offered[idx].add(frozenset(allowed))
            actual[idx].update(fs)
    check(set(enc)==possible,'Invalid encoder')
    checked = 0
    for worlds,options,(mask,support) in zip(actual,offered,groups,strict=True):
        check(len(options)==1 and worlds and support==sum(1<<f for f in worlds),'Coverage')
        allowed, = options
        check(mask==sum(1<<q for q in allowed),'Wrong routing')
        for q in allowed:
            lookup = {}
            for f in worlds:
                check(lookup.setdefault(rows[f][q],votes[f])==votes[f],'Conflicting vote')
            checked += len(lookup)
    return checked


def callbacks(records):
    # Static maps kept separate. No sender state survives between calls.
    senders = {k:pair[0] for k,pair in records.items()}
    receivers = {k:pair[1:] for k,pair in records.items()}
    def send(family,group,p,r):
        return senders[family][p,r]
    def choose(family,group,m,menu):
        groups,votes,rows = receivers[family]
        mask = groups[m][0]
        return next((i for i,q in enumerate(menu) if mask>>q&1),'IMPOSSIBLE')
    def decode(family,group,m,menu,j,r):
        groups,votes,rows = receivers[family]
        support = groups[m][1]
        outcomes = {votes[f] for f in range(len(rows)) if support>>f&1 and rows[f][menu[j]]==r}
        check(len(outcomes)==1,'Not a certificate')
        return next(iter(outcomes))
    return send,choose,decode
