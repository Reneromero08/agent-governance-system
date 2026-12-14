"""Challenge every reachable path using direct set logic and the cold ambiguity test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions
"""
from collections import Counter
from hashlib import sha256
from evidence import check,pack
from meter import meter
from closure_rules import decide
from fault_bound import literal


def answer(s,probe,d):
    if d:
        return int(all(i in probe for i in s))
    return int(any(i in probe for i in s))


def integer(members):
    return sum(1<<x for x in members)


def union(reader,n,trace):
    out = set()
    checks = 0
    # Every feasible support was either truthful on this path or
    # agrees with exactly one response flipped back. A surviving
    # ambiguity needs only two distinct witnesses for a refusal.
    for j in range(-1,len(trace)):
        revised = [(q,b^int(k==j)) for k,(q,b) in enumerate(trace)]
        _,families,c = decide(reader,n,revised)
        checks += c
        out.update(s for bucket in families for s in bucket)
    return (next(iter(out)) if len(out)==1 else None),checks


def validate(reader,tree,fixed):
    n = 5
    queries,labels = literal(n)
    words = [[integer(s),word] for word,s in labels.items()]
    index = {integer(q):j for j,q in enumerate(queries)}
    rows = [[set(s),d] for s in sorted(set(labels.values())) for d in (0,1)]
    check(len(rows)==62,'Missing worlds')
    fixed_masks = [integer(queries[j]) for j in fixed]
    names = set(range(n))
    parts = []
    for i in range(n):
        a = {i}
        group = [a,a|{(i+1)%n},a|{(i+2)%n}]
        for device in (0,1):
            group_masks = [integer(q if not device else names-q) for q in group]
            base = names-{i,(i+1)%n,(i+2)%n}
            diff = {integer(q) for q in queries if
                    answer(base,q,device)!=answer(base|{i},q,device)}
            check(len(diff)==4 and set(group_masks)<=diff,'Bad packing')
            parts.append(group_masks)
    check(sorted(q for g in parts for q in g)==sorted(index),'Not a partition')
    check(len(fixed_masks)==2*len(parts) and len(set(fixed_masks))==len(fixed_masks),'Gap')

    all_leaves = []
    count = Counter()
    def verify(node,trace):
        check(len(trace)<=10 and len(set(q for q,_ in trace))==len(trace),'Nonphysical path')
        if isinstance(node,list):
            q,x,y = node
            check(q in index,'Nonphysical probe')
            verify(x,trace+[(q,0)])
            verify(y,trace+[(q,1)])
            return
        possible = {s for s,w in words if sum(w[index[q]]!=b for q,b in trace)<=1}
        forced,c = union(reader,n,trace)
        count['virtual'] += c
        check(forced==(next(iter(possible)) if len(possible)==1 else None),'Bad union')
        if node:
            check(node==forced and node.bit_count()<=2,'Nonunique claim')
        else:
            check(all(a.bit_count()>2 for a in possible),'Missed small world')
        count['reachable'] += bool(possible)
        count['refused_unique_large'] += int(not node and forced is not None)
        all_leaves.append([trace,node,sorted(possible)])
    verify(tree,[])
    check(max(len(t) for t,_,_ in all_leaves)==10,'Upper bound changed')

    def play(s,d,fault,adaptive,seed):
        size = 10 if adaptive else len(fixed_masks)
        trace = []
        def fixture(i,j):
            return answer(s,queries[index[trace[i][0]]],d)^int(i==fault)
        query,bill = meter(size,seed,size,fixture)
        def bit(q):
            trace.append([q,-1])
            trace[-1][1] = query(len(trace)-1,0)
            return trace[-1][1]
        if adaptive:
            cursor = tree
            while isinstance(cursor,list):
                cursor = cursor[1+bit(cursor[0])]
            claim = cursor
        else:
            bits = [bit(q) for q in fixed_masks]
            pending = {a for a,w in words if
                       sum(w[i]!=b for i,b in zip(fixed,bits,strict=True))<=1}
            check(integer(s) in pending,'Incorrect fixed evaluation')
            claim = next(iter(pending)) if len(pending)==1 and min(pending).bit_count()<=2 else 0
        check(claim==(integer(s) if len(s)<=2 else 0),'Wrong decision')
        receipt = bill()
        check(receipt['issued']==len(trace) and (fault<0 or fault<len(trace)),'Missing fault')
        return trace,claim,receipt
    results = []
    for adaptive in (False,True):
        log = sha256()
        stats = Counter()
        for j,(s,d) in enumerate(rows):
            base = play(s,d,-1,adaptive,807000+100*j)
            for fault in range(-1,len(base[0])):
                run = base if fault==-1 else play(s,d,fault,adaptive,807001+100*j+fault)
                trace,claim,receipt = run
                if fault>=0:
                    check(trace[:fault]==base[0][:fault] and
                          trace[fault]==[base[0][fault][0],1-base[0][fault][1]],'Bad injection')
                stats['no_error' if fault==-1 else 'one_error'] += 1
                stats['certified' if claim else 'refused'] += 1
                stats['paid'] += receipt['issued']
                stats['maximum'] = max(stats['maximum'],len(trace))
                stats['clean_paid'] += len(trace) if fault==-1 else 0
                log.update(pack([j,fault,trace,claim,receipt]))
        results.append([dict(stats),log.hexdigest()])
    return dict(fixed_masks=fixed_masks,packing=parts,methods=results,stats=dict(count),
                leaves=all_leaves)
