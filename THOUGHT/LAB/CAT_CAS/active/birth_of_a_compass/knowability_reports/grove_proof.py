"""Verify the permanent ceiling and the extra directed pulses theorem.

FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_grove.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock
from verify_grove import ROOT,digest,classes,links,files,readings,counts
from collections import Counter
import json

def bound(tree):
    labels,kids = tree
    n = len(labels)
    down = [None]*n
    table = {}
    cost = groups = largest = 0
    for u in reversed(range(n)):
        block = tuple(down[v] for v in kids[u])
        key = labels[u],block
        down[u] = table.setdefault(key,len(table))
        sizes = Counter(block)
        cost += len(block)-len(sizes)
        groups += sum(r>1 for r in sizes.values())
        largest = max([largest]+list(sizes.values()))
    route = [(down[0],)]+[None]*(n-1)
    for i,children in enumerate(kids):
        for v in children:
            route[v] = route[i]+(down[v],)
    cap = sum(r==1 for r in Counter(route).values())
    neighbors = links(kids)
    c = classes(labels)
    rounds = 0
    while True:
        nxt = classes(zip(c,readings(neighbors,c)))
        if len(set(nxt))==len(set(c)):
            break
        c = nxt
        rounds += 1
    assert len(set(zip(route,c)))==len(set(route))==len(set(c))
    assert counts([c])==[cap]
    # Static proof witness only. Decode the occurrence tags and combine
    # them with the downward type and the now unique parent history.
    assigned = [()]+[None]*(n-1)
    used = 0
    for u,row in enumerate(kids):
        ranks = Counter()
        for v in row:
            i = ranks[down[v]]
            ranks[down[v]] += 1
            pulses = tuple(t for t in range(1,largest) if t==i)
            used += len(pulses)
            assigned[v] = assigned[u]+((down[v],pulses),)
    assert used==cost and len(set(assigned))==n
    return n,cap,cost,groups,largest,rounds

def totals():
    ledger=json.loads((ROOT/'grove_ledger.json').read_bytes())
    for p,rows in ledger.items():
        measures = []
        for j,d,tree in files(p):
            values=bound(tree)
            n,cap,cost,groups,largest,steps=values
            assert n==rows[j]['n'] and cap>=rows[j]['ceiling'][-1]
            measures.append(values)
            if p=='syntax' and j==7:
                witness=rows[j]['scores']['live']['routes'][2]
                print(d['path'],[(a,b,tree[0][a],tree[0][b]) for a,b,*rest in witness])
        info = [sum(v) if j<4 else max(v) for j,v in enumerate(zip(*measures))]
        assert info==dict(records=[3452,148,2393,681,114,4],
                          syntax=[13512,8738,1374,914,15,9])[p]
        print(p,info)


if __name__=='__main__':
    assert __debug__
    assert digest((ROOT/'grove_ledger.json').read_bytes())=='63e67f5c3b80effd1fe770f7218dfa082252034c22e37996a8d7a9634cac2906'
    totals()
    src = (ROOT/'Grove.lean').read_text()
    lock,key = extract_locked_skeleton(src)
    assert key=='025570686f82d4d82afef26f6fa4e08b30bde7cf9c738a01e0a3264c00e7b31d'
    bad = src.replace(': i = j := by',': i = j + 1 := by')
    assert bad!=src and not verify_repair_preserves_lock(lock,bad)[0]
    p = certify_lean_source(src, original_locked_source=lock)
    assert p.passed and p.status=='lean_kernel_verified'
    assert p.compiler_output.count("'Grove.")==3 and 'sorry' not in p.compiler_output
    print(p.status,p.certificate_sha256,p.compiler_output)
