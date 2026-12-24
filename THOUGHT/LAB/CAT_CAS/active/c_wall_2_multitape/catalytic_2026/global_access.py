"""Check arbitrary-order state arguments on finite independent-set predicates.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_access
CORE_TARGET: general multitape C-Wall 2
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: generic necessary condition and constructive escape, not a new core solver
Research-Gate: diagnostic proof witnesses and direct controls only
REPRO: python3 -B global_access.py --check
CONSTRUCTION INPUTS: public edges, read-only marks and a two-bit bank
VERIFICATION INPUTS: reference answer, retained histories and seed snapshots
"""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE/'global_access.json'


def need(ok, label):
    if not ok:
        raise ValueError(label)


def edges(n):
    return [(i,i ^ (1<<j)) for i in range(n) for j in range(n.bit_length()-1)
            if not (i>>j)&1]


def reference(n, graph, x):
    return (x.bit_count()%2 == 0 and
            all(not (x>>i & x>>j & 1) for i,j in graph))


def stream(n, graph, x, z, erase=False):
    parity = bad = 0
    for i in range(n):
        parity ^= (x>>i)&1
    for e,(i,j) in enumerate(graph):
        target = e&1
        if (z>>(1-target))&1:
            i,j = j,i
        a, b = (x>>i)&1, (x>>j)&1
        product = (z>>target)&b
        z ^= a<<target
        product ^= (z>>target)&b
        z ^= a<<target
        bad |= product
    return not (parity | bad), z & ~1 if erase else z


def first(n,x,z,near):
    # Addresses 1..m-1 or m+1..n-1. Forget the selector before the cut.
    s = x&1
    z ^= s
    danger = odd = invalid = 0
    known = 1
    for j in range(1,n//2):
        i = j+s*(n//2)
        known |= 1<<i
        if x>>i&1:
            odd ^= 1
            invalid |= danger>>i&1
            danger |= near[i]
    # 'known' is an audit log. Only the returned tuple on the left survives.
    return (z,odd,invalid,danger), known


def second(n,read,state,near):
    z,odd,invalid,danger = state
    s = read(0)
    z ^= s
    if s:
        odd ^= 1
        invalid |= danger&1
        danger |= near[0]
    for j in range(n//2):
        i = n//2 if j == 0 else j+(1-s)*(n//2)
        if read(i):
            odd ^= 1
            invalid |= danger>>i&1
            danger |= near[i]
    return not (invalid | odd), z


def histories(n,graph):
    near = [0]*n
    for i,j in graph:
        near[i] |= 1<<j
        near[j] |= 1<<i
    all_bits = (1<<n)-1
    by_state, groups = defaultdict(set), defaultdict(list)
    accepted = splices = 0
    for x in range(1<<n):
        good = reference(n,graph,x)
        for z in range(4):
            state,A = first(n,x,z,near)
            log = {}
            def live(i):
                log[i] = x>>i&1
                return log[i]
            need(second(n,live,state,near) == (good,z),'adaptive execution')
            if not good:
                continue
            accepted += 1
            need(all(not reference(n,graph,x^(1<<j)) for j in range(n)),'isolation')
            tail = x & ~A
            one = tail & -tail if (x&A).bit_count()%2 else 0
            y = (x&A) | one
            need(reference(n,graph,y) and first(n,y,z,near)==(state,A),'completion')
            B = {}
            def extension(i):
                B[i] = (y>>i)&1
                return B[i]
            need(second(n,extension,state,near)==(True,z),'extension')
            old = {i:t for i,t in B.items() if A>>i&1}
            # Decoder is given only state, optional one and old exceptions.
            called = set()
            def guided(i):
                called.add(i)
                return old.get(i,(one>>i)&1)
            need(second(n,guided,state,near)==(True,z),'guided')
            recovered = all_bits ^ sum(1<<i for i in called if i not in old)
            need(A == recovered and len(old)<=1, 'prefix set')
            overlap = tuple((i,t) for i,t in log.items() if A>>i&1)
            need(len(overlap)==1,'repeat budget')
            by_state[state].add(A)
            groups[state,A,overlap].append((x,z))
    for (_,A,_),pairs in groups.items():
        need(len(set(x for x,z in pairs))==len(pairs),'seed collision')
        for x,z in pairs:
            for y,t in pairs:
                need(reference(n,graph,(x&A)|(y&~A)) and z==t,'splice')
                splices += 1
        forced = all_bits
        for x,z in pairs:
            forced &= ~x
        for i,j in graph:
            if (A>>i ^ A>>j)&1:
                need(forced>>i&1 or forced>>j&1, 'cover')
    multi = sum(len(s)>1 for s in by_state.values())
    return dict(n=n,accepted_seeded=accepted,states=len(by_state),multiple_sets=multi,
                classes=len(groups),splices=splices)


def rank(rows):
    base = {}
    for x in rows:
        while x:
            if x.bit_length() not in base:
                base[x.bit_length()] = x
                break
            x ^= base[x.bit_length()]
    return len(base)


def masks(indices):
    a = [0]
    for i in indices:
        a += [x|(1<<i) for x in a]
    return a


def matrix_check(n,graph,answers):
    cuts = [range(n//2)] if n==16 else combinations(range(n),n//2)
    result = []
    for cut in cuts:
        A = set(cut)
        B = set(range(n))-A
        cols = masks(B)
        r = rank(sum(answers[i|j]<<t for t,j in enumerate(cols)) for i in masks(A))
        # Greedy induced matching on edges crossing the cut.
        hit = set()
        matching = []
        for i,j in graph:
            if (i in A) != (j in A) and i not in hit and j not in hit:
                matching.append((i,j))
                for u,v in graph:
                    if i in (u,v) or j in (u,v):
                        hit.update((u,v))
        k = len(matching)//2*2
        need(r >= 1<<max(0,k-1),'rank')
        result.append((r,k))
    return dict(cuts=len(result),minimum=min(r for r,k in result),
                maximum=max(r for r,k in result),max_even_matching=max(k for r,k in result))


def run():
    data = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(),cases=[])
    for n in (4,8,16,0):
        graph = edges(n)
        n = n or 8
        answers = [reference(n,graph,x) for x in range(1<<n)]
        wrong = 0
        for x,good in enumerate(answers):
            for z in range(4):
                need(stream(n,graph,x,z)==(good,z),'stream')
                val,back = stream(n,graph,x,z,True)
                need(val==good,'sham')
                wrong += int(back != z)
        need(wrong==2*(1<<n),'fault not detected')
        # Without the even test both zero and every single mark are accepted.
        need(all(i!=j for i,j in graph),'loop')
        data['cases'].append(dict(n=n,edges=len(graph),verdicts=sum(answers),
            runs=4*(1<<n),erased=wrong,isolated_without_parity_at_zero=False,
            matrix=matrix_check(n,graph,answers),
            history=histories(n,graph) if n<=8 else None))
    need(any(t["history"]["multiple_sets"] for t in data["cases"] if t["edges"] and t["history"]), "no merged adaptive sets on nonempty graphs")
    return data


if __name__=='__main__':
    need(sys.argv[1:] in (['--check'],['--record']),'choose --check or --record')
    data = run()
    result = json.dumps(data,sort_keys=True,indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with OUT.open('x',encoding='ascii') as f:
            f.write(result)
    else:
        need(OUT.read_text(encoding='ascii')==result,'receipt drift')
    print(data['cases'])
