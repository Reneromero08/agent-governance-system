"""Post-grade certificate search for one fixed first measurement.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, the already graded wirings, reflected frames, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B capacity62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
import sys
import numpy as np
from source62 import require,fetch,seal,hashes
from relative62 import relative,simulate,encode,topology
from blind62 import N,PANEL,opening,sources

BLIND = "ea5f1c40cb48a137368d7f08d14191abb8c592015f88bb4c078bdce850032014"


def orbits(d):
    # Compare every absolute word with every rotation and reflection.
    classes = {}
    for word in product(range(4),repeat=d):
        name = min(tuple((v-word[0])*sign%4 for v in word) for sign in (1,-1))
        gram = tuple((1,0,-1,0)[(a-b)%4] for a,b in combinations(word,2))
        require(classes.setdefault(gram,name)==name,"merged distinct orbits")
    count = (4**(d-1)+2**(d-1))//2
    require(len(classes)==len(set(classes.values()))==count,"wrong quotient")
    return count


def solve(W,legal,first,c):
    if len(W)>36:
        return None
    root = legal.index(first)
    counts = np.array([[(w&q).bit_count() for q in legal] for w in W],dtype=np.int8)
    c["counts"] += counts.size
    delta = (counts-counts[:,[root]])%4
    # 0 = only an unoriented axis, 1 or 3 = orientation defined
    # by the first odd observation. No absolute heading available.
    label = np.stack((np.minimum(delta,(-delta)%4),delta,(-delta)%4))
    full = (1<<len(legal))-1

    @lru_cache(None)
    def separating(a,b):
        c.update(pair_tables=1,pair_entries=len(legal))
        return int.from_bytes(np.packbits(label[a]!=label[b],bitorder="little").tobytes(),"little")

    def branch(path,subplans):
        q = legal[path[-1]]
        earlier = [legal[j] for j in path[:-1]]
        children = {}
        for states,sub in subplans:
            names = {relative(W[i],earlier,q) for _,i in states}
            require(len(names)==1 and not names.intersection(children),"not observable")
            children[names.pop()] = sub
        return [q,children]

    def split(states,j):
        parts = {}
        for s,i in states:
            b = int(label[s,i,j])
            # On this branch orient every possible world by the same
            # observed reference. Its actual sign can differ by world.
            t = (int(delta[i,j])+1)//2 if b%2 and not s else s
            parts.setdefault(b,[]).append((t,i))
        return list(parts.values())

    def visit(states,path):
        c["nodes"] += 1
        if len(states)==1:
            return [W[states[0][1]]]
        if len(path)==3:
            # Intersect sets of legal distinguishing probes for every
            # pair rather than branching on the final question.
            available = full^encode(path)
            for a,b in combinations(states,2):
                available &= separating(a,b)
                c["intersections"] += 1
                if not available:
                    return None
            j = (available&-available).bit_length()-1
            return branch(path+[j],[([x],[W[x[1]]]) for x in states])

        fixed = bool(states[0][0])
        require(all(bool(s)==fixed for s,i in states),"inconsistent anchor")
        d = 3-len(path)
        oriented = 4**d
        folded = (oriented+2**d)//2
        cap = [oriented]*4 if fixed else [folded,oriented,folded]
        view = label[tuple(np.array(states).T)]
        bills = np.stack([(view==j).sum(axis=0) for j in range(len(cap))])
        allowed = (bills<=np.array(cap)[:,None]).all(axis=0)
        allowed[path] = False
        c.update(checked=len(legal)-len(path),survived=int(allowed.sum()),
                 labels=view.size,slots=bills.size)
        # Prefer groups with the most spare capacity. This only affects
        # ordering. Never discard a solution on the basis of its rank.
        rank = (bills*(oriented*folded//np.array(cap))[:,None]).max(axis=0)
        order = np.flatnonzero(allowed)
        for j in order[np.argsort(rank[order],kind="stable")].tolist():
            c["attempts"] += 1
            blocks = sorted(split(states,j),key=len,reverse=True)
            parts = []
            for block in blocks:
                tree = visit(block,path+[j])
                if tree is None:
                    break
                parts.append((block,tree))
            else:
                return branch(path+[j],parts)
        return None

    tree = visit([(0,i) for i in range(len(W))],[root])
    return None if tree is None else [first,{"":tree}]

def run(mode):
    prior,tag = fetch("blind62")
    plans,key = fetch("plans62")
    require(tag==BLIND and key==prior["source"] and plans["sources"]==sources(),"history")
    counts = [orbits(d) for d in range(1,6)]
    gen = topology()
    records = []
    totals = {}
    work = {}
    for j in PANEL:
        y,h,trees = plans["cases"][j]
        wire,v,W = opening(gen,j)
        require(y==v and len(W)==h,"family")
        legal = [encode(a) for a in combinations(range(N),3) if encode(a) not in set(wire)]
        trial = {}
        for method,root in (("learn",trees["learn"][2]),("first",legal[0])):
            c = Counter()
            require(root is not None or h>36,"no initial proposal")
            tree = solve(W,legal,root,c)
            bill = simulate(tree,W,{w:w for w in W},set(legal),"relative",4) if tree else None
            require(not bill or bill["won"]==h,"partial solution")
            arms = ("learn","greedy","wide_same") if method=="learn" else ("wide","sample")
            require(bill or all(not prior["receipts"][j][1][name]["solved"] for name in arms),
                    "missed existing solution")
            trial[method] = dict(first=root,work=c,tree=tree,bill=bill)
            work.setdefault(method,Counter()).update(c)
            total = totals.setdefault(method,Counter())
            total.update(cases=1,solved=int(bool(tree)),beyond=int(bool(tree) and h>16),
                         capped=int(h>36),missed=int(not tree and h<=36))
            if bill:
                total.update(bill)
        records.append([h,trial])
        if j%16==15:
            print(j+1,totals,flush=True)
    print(counts,work,flush=True)
    seal("capacity62",dict(prior=tag,files=hashes("capacity62.py"),orbits=counts,records=records,
                           totals=totals,work=work),mode)


if __name__=="__main__":
    run(sys.argv[1])
