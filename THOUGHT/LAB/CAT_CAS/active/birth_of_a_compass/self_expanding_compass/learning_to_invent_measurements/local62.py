"""Use the earlier inverse on the transpose of a measurement problem.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, disjoint wiring, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B local62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from collections import Counter
from itertools import combinations
from math import comb
from random import Random
import sys
from source62 import base,require,seal,fetch,hashes
from writer62 import load
from run62 import READER
from transfer61 import topology,SHA
from search61 import Book
from machine62 import emit

ARMS = ("learn","direct","fixed","random","address","pair","menu","greedy")
HISTORY = "2c9055180f000ed2031ab68b4f04fd7209dc2a45c1bab066f68ab38273a733c6"


def encode(sites):
    return sum(1<<s for s in sites)


def word(x,rows):
    return sum(((x&r).bit_count()&1)<<j for j,r in enumerate(rows))


def ranked(masks,W,Y,c):
    # Count separated pairs with *different forecasts*. Preserve emission
    # order within tied scores. Deduplicate complementary partitions.
    h = len(W)
    live = (1<<h)-1
    groups = Counter()
    for j,y in enumerate(Y):
        groups[y] |= 1<<j
    ranked_rows = []
    for q in masks:
        c.update(profiles=1,parities=h,groups=len(groups))
        p = word(q,W)
        a = p.bit_count()
        if not a or a==h:
            continue
        diff = a*(h-a)-sum((g&p).bit_count()*(g&(live^p)).bit_count() for g in groups.values())
        if diff:
            ranked_rows.append((diff,min(a,h-a),p,q))
    seen = set()
    for _,_,p,q in sorted(ranked_rows,key=lambda r:r[:2],reverse=True):
        if p not in seen:
            seen.update([p,live^p])
            yield p,q


def translate(n,W,rows,seed,banned,inverse,c):
    h = len(W)
    seen = (1<<(h+3))-1
    sites = ((1<<n)-1)<<(h+3)
    full = (1<<h)-1
    books = {}
    for p,_ in rows:
        for i in range(3):
            # One point of each color is required. Thus every accepted
            # solution is of size three even if a cheaper one-site probe
            # would give the same signs. Private outputs return site IDs.
            if i not in books:
                colors = [j%3 for j in range(n)]
                Random(seed+901*i).shuffle(colors)
                columns = [word(1<<j,W)|(1<<(h+t))|(1<<(h+3+j)) for j,t in enumerate(colors)]
                c.update(parities=n*h,builds=1)
                books[i] = Book(columns,n+h+3,c)
            for v in (p,full^p):
                c["calls"] += 1
                ans = books[i].solve(seen,sites,v|(7<<h),3,inverse,c,True)
                if not ans:
                    continue
                require(ans[0]==3,"color constraints")
                for out in ans[1]:
                    q = out>>(h+3)
                    c["checked"] += 1
                    if q not in banned:
                        require(q.bit_count()==3 and word(q,W)==v,"false translation")
                        return q
    return None


def plan(n,k,wire,tgt,menu,W,arm,code,inverse,seed,c):
    m = n.bit_length()
    size = (1<<n)-1
    if arm in ("fixed","learn","address","direct"):
        program = {"fixed":221,"address":1}.get(arm,code)
        masks = [q&size for q in emit(program,m,k)]
        c.update(formed=len(masks),source_sites=len(masks)*((1<<m)-1))
    elif arm=="random":
        rng = Random(seed+39018)
        masks = [rng.getrandbits(n) for _ in range(m*k)]
        c.update(formed=len(masks),source_sites=n*len(masks))

    def step(W,used,depth):
        Y = [word(x,tgt) for x in W]
        c.update(tree_nodes=1,parities=len(W)*len(tgt))
        if len(set(Y))==1:
            return [Y[0]]
        if depth==4:
            return [None]

        def choose():
            banned = wire|used
            if arm=="pair":
                d = W[0]^next(x for x,y in zip(W,Y) if y!=Y[0])
                for j in range(n):
                    if d>>j&1:
                        for u,v in combinations([i for i in range(n) if not d>>i&1],2):
                            c["pair_trials"] += 1
                            q = encode((j,u,v))
                            if q not in banned:
                                return q
                return None
            if arm=="greedy":
                c["triples"] += comb(n,3)
                offered = (encode(js) for js in combinations(range(n),3))
            elif arm=="menu":
                offered = menu
                banned = used
            elif arm=="direct":
                offered = (q for q in masks if q.bit_count()==3)
            else:
                return translate(n,W,ranked(masks,W,Y,c),seed,banned,inverse,c)
            allowed = (q for q in offered if q not in banned)
            return next((q for _,q in ranked(allowed,W,Y,c)),None)

        q = choose()
        if q is None:
            return [None]
        c.update(splits=1,parities=len(W))
        children = [[],[]]
        for x in W:
            children[(x&q).bit_count()&1].append(x)
        require(all(children),"empty branch")
        return [q]+[step(part,used|{q},depth+1) for part in children]
    return step(W,set(),0)


def cases():
    data,key = base.fetch("oppose61")
    require(key==HISTORY,"old openings")
    for n,m,t,k,i,s in ((14,13,10,4,60,61526090),(16,18,14,5,19,61222069)):
        mask,y = data["record"][str(n)][i]["directed"]["trace"][0][:2]
        require(mask==(1<<m)-1,"prefix")
        yield n,m,t,k,s,y
    for n,m,t,k in ((14,9,10,4),(17,11,12,5)):
        for i in range(64):
            yield n,m,t,k,62581050+1000*n+i,None


def wiring(gen,n,m,t,seed):
    total = m+t+12
    _,raw = gen(n,4*total,0.,seed)
    wire = list(dict.fromkeys(encode(z[:3]) for z in raw))[:total]
    require(len(wire)==total and all(q.bit_count()==3 for q in wire),"wiring")
    return wire


def interventions(n,k):
    for d in range(k+1):
        yield from combinations(range(n),d)


def provenance():
    return dict(source=hashes("local62.py","LOCAL.md","machine62.py","writer62.py"),
                parent=base.hashes("transfer61.py","search61.py"),topology=SHA,history=HISTORY)


def propose(mode,dev=False):
    code,old,key = (238,0x9b66,READER) if dev else load()
    require(key==READER,"reader")
    # A dense split can be impossible once all triples containing its
    # only distinguishing position are unavailable.
    blocked = {encode(s) for s in combinations(range(5),3) if 0 in s}
    require(translate(5,[0,1],[(2,1)],1234,blocked,old,Counter()) is None,"illegal shortcut")
    gen = topology()
    logs = []
    todo = list(cases())
    if dev:
        todo = todo[:2]+[(17,11,12,5,620006+i,None) for i in range(4)]
    for j,(n,m,t,k,seed,y) in enumerate(todo):
        wire = wiring(gen,n,m,t,seed)
        if y is None:
            y = word(encode(Random(seed+71291).sample(range(n),k)),wire[:m])
        W = [x for sites in interventions(n,k) if word(x:=encode(sites),wire[:m])==y]
        require(W,"impossible signs")
        runs = {}
        for arm in ARMS:
            c = Counter()
            tree = plan(n,k,set(wire),wire[m:m+t],wire[-12:],W,arm,code,old,6208401+j,c)
            runs[arm] = [tree,c]
        if dev:
            print(j,len(W),{a:(v[0][0],v[1]["splits"]) for a,v in runs.items()})
        logs.append([n,m,t,k,seed,y,len(W),runs])
    if not dev:
        seal("trees62",dict(inputs=provenance(),reader=key,logs=logs),mode)


def audit(n,m,t,k,seed,y,wire,worlds,arm,tree):
    allowed = set(wire[-12:] if arm=="menu" else ())
    positions = {r:{i for i in range(n) if r>>i&1} for r in wire}
    def response(sites,q):
        if q not in positions:
            positions[q] = {i for i in range(n) if q>>i&1}
        return len(positions[q].intersection(sites))%2

    costs = []
    outcomes = set()
    complete = 0
    reached = set()
    true = set(Random(seed+71291).sample(range(n),k))
    path = None
    for sites in worlds:
        target = sum(response(sites,q)<<i for i,q in enumerate(wire[m:m+t]))
        outcomes.add(target)
        node = tree
        queries = set()
        bits = ()
        while len(node)>1:
            q = node[0]
            require(len(node)==3 and 0<q<1<<n and q.bit_count()==3 and q not in queries and
                    (q in allowed if arm=="menu" else q not in wire),"illegal triple")
            bit = response(sites,q)
            queries.add(q)
            bits += (bit,)
            node = node[1+bit]
        require(len(queries)<=4 and node in ([None],[target]),"bad forecast")
        reached.add(bits)
        complete += node!=[None]
        costs.append(len(queries))
        if sites==true:
            path = [int(node!=[None]),len(queries)]
    def leaves(v):
        return 1 if len(v)==1 else leaves(v[1])+leaves(v[2])
    require(path and len(reached)==leaves(tree),"unreachable branch")
    floor = (len(outcomes)-1).bit_length()
    forced = int(complete==len(costs))
    worst = max(costs)
    require(not forced or worst>=floor,"floor")
    return Counter(n=1,worlds=len(costs),resolved=complete,forced=forced,at_bound=forced*(worst==floor),
        paid_all=sum(costs),floor=floor,possible=int(floor<=4),worst=worst,distinct=len(outcomes),
        actual=path[0],paid=path[1],opened=m,sites=3*(path[1]+m),trivial=int(not floor),
        joined=int(forced and len(reached)<len(costs)))


def grade(mode):
    packet,tag = fetch("trees62")
    require(packet["inputs"]==provenance() and packet["reader"]==READER,"drift")
    gen = topology()
    totals = {a:Counter() for a in ARMS}
    work = {a:Counter() for a in ARMS}
    checks = []
    for j,(row,spec) in enumerate(zip(packet["logs"],cases(),strict=True)):
        n,m,t,k,seed,y,count,runs = row
        require(tuple(row[:5])==spec[:5] and (spec[-1] is None or spec[-1]==y)
                and set(runs)==set(ARMS),"case")
        wire = wiring(gen,n,m,t,seed)
        prefix = [{i for i in range(n) if r>>i&1} for r in wire[:m]]
        worlds = [set(s) for s in interventions(n,k)
                  if all(len(q.intersection(s))%2==(y>>i&1) for i,q in enumerate(prefix))]
        require(len(worlds)==count,"compatible family")
        receipt = {}
        for a,(tree,c) in runs.items():
            row = audit(n,m,t,k,seed,y,wire,worlds,a,tree)
            receipt[a] = row
            if j>=2:
                totals[a].update(row)
                work[a].update(c)
            elif a=="learn":
                print("old",n,dict(row))
        checks.append(receipt)
    pairs = {}
    for a in ARMS:
        pairs[a] = Counter()
        for v in checks[2:]:
            i,b = v["learn"],v[a]
            pairs[a].update(won=int(i["forced"]>b["forced"]),lost=int(i["forced"]<b["forced"]),
                            both=i["forced"]*b["forced"])
        print(a,dict(totals[a]),dict(pairs[a]),flush=True)
    common = {str(n):dict(cases=64,interventions=64*sum(comb(n,j) for j in range(k+1)))
              for n,k in ((14,4),(17,5))}
    seal("local62",dict(receipts=tag,shared=common,totals=totals,work=work,pairs=pairs,cases=checks),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        propose("check")
        grade("check")
    elif sys.argv[1:]==["record"]:
        propose("record")
        grade("record")
    else:
        raise SystemExit("check or record")
