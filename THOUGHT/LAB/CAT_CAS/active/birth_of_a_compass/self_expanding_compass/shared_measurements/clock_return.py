"""Apply the frozen rule retrospectively to all six original clocks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from collections import Counter, defaultdict
from itertools import combinations, product
import sys

from share_base import (PLACE, check, cli, hashes, ident, load, open_record,
                        save, seal)
from fit_share import predict, recover, types
from transfer_base import (CAPS, HERE, KIND, OUTSIDE, bind, proof)
from encode_sender import discover, paint, problem, tag
from use_sender import apply, clock_rows

POLICY = "34cb91b9f1479bdf33974612cd9830b73b5a11e0ae2c0ff16c964a1f2e9b2422"
PRIOR = "12a36c87053c2375375d91335d996e4457a44c00441412039814f95f4a91501c"
CLOCK = "compass.return_to_clock.v1"
FILES = ("clock_return.py", "../outside_handoff/use_sender.py")


def graph(rows):
    labels = defaultdict(set)
    for (y,u),g,t in rows:
        check(y==t, "Local value disagrees")
        labels[g,u].add(y)
    # Every receiver can recover the lag from the context alone.
    check(len({g for g,u in labels})==len(labels), "Unshared lag")
    edges = defaultdict(set)
    for (_,u),ys in labels.items():
        for pair in combinations(sorted(ys),2):
            edges[pair].add(u)
    return edges


def triangles(edges):
    seen = sorted({x for e in edges for x in e})
    return [t for t in combinations(seen,3) if all(p in edges for p in combinations(t,2))]


def programs(edges,levels,rule):
    motifs = triangles(edges)
    for tail in product((0,1), repeat=len(levels)-1):
        # Count even the constant control, modulo complement.
        m = dict(zip(levels,(0,)+tail,strict=True))
        signatures = [types([{m[u] for u in edges[e]} for e in combinations(t,2)]) for t in motifs]
        yield m,all(predict(rule,s) for s in signatures)


def encode(rows,partition):
    leaves = {}
    for (d,u),g,y in rows:
        leaves.setdefault((d,partition[u]),{})[tag(g)] = y
    indexes = sorted(leaves)
    colors,work,_ = paint([leaves[k] for k in indexes],2)
    if colors is None:
        return None,work
    assignment = dict(zip(indexes,colors,strict=True))
    decoders = [{} for _ in range(max(colors)+1)]
    for k,bit in assignment.items():
        for context,target in leaves[k].items():
            check(decoders[bit].setdefault(context,target)==target, "Ambiguous")
    branches = {}
    for (d,u),g,y in rows:
        branches.setdefault(tag(d),{})[tag(u)] = assignment[d,partition[u]]
    # The extra read is unnecessary if all reachable values send one symbol.
    tree = {d:(next(iter(v.values())) if len(set(v.values()))==1 else [1,v])
            for d,v in branches.items()}
    return dict(sender=[0,tree],receiver=decoders),work


def study(name,rows,policy,rule,prior):
    depth,cap = CAPS[name]
    old = discover(problem(rows,depth),policy,cap,list(range(len(rows[0][0]))))
    check(ident(old)==ident(prior["canonical"]["final"]) and prior["conditions"]==ident(rows),
          "Starting policy drift")
    if old["program"] is not None:
        return dict(kept=True,program=old["program"])
    check(depth==cap==2 and old["readable"], "Wrong problem")
    sample = sorted(set(rows))
    edges = graph(sample)
    labels = sorted({x[1] for x,g,y in sample})
    viable,work,chosen,best,total,hits = 0,0,None,None,0,0
    for m,allowed in programs(edges,labels,rule):
        total += 1
        if not allowed:
            continue
        viable += 1
        answer,calls = encode(sample,m)
        work += calls
        if answer is not None:
            hits += 1
            if chosen is None:
                chosen,best = sorted(m.items()),answer
    # Record a separate uncompressed lag control for every failed starting tree.
    raw,bill = encode(sample,{u:u for u in labels})
    return dict(kept=False,triangles=triangles(edges),partitions=total,screened_in=viable,
                solve_steps=work,feasible=hits,selected=chosen,program=best,
                raw_control=raw,raw_cost=bill)


def seal_programs(write):
    _,rule,policy = recover(POLICY)
    prior = open_record((HERE/"senders.holo").read_bytes(),PRIOR,KIND)
    data = {}
    for name,rows,_ in bind().clock_tasks():
        data[name] = study(name,rows,policy,rule,prior["discoveries"][name])
        print(name,{k:v for k,v in data[name].items() if k not in ("program","raw_control")},
              flush=True)
    check(len(data)==6, "Missing clocks")
    parent = dict(policy=POLICY,original=PRIOR,sender_proof=proof(),tasks=data,
                  outside=OUTSIDE,files=hashes(*FILES))
    save("clocks.holo",seal(CLOCK,parent),write)


def bipartite(rows,partition):
    # Independent parity propagation over the original clock contexts.
    neighbors = defaultdict(set)
    need = defaultdict(set)
    for (d,u),g,y in rows:
        check(d==y, "Bad clock labels")
        need[g].add((d,partition[u]))
    for requests in need.values():
        for a,b in combinations(requests,2):
            if a[0]!=b[0]:
                neighbors[a].add(b)
                neighbors[b].add(a)
    assigned = {}
    for node in neighbors:
        if node in assigned:
            continue
        assigned[node] = 0
        todo = [node]
        while todo:
            left = todo.pop()
            for right in neighbors[left]:
                if right in assigned:
                    if assigned[right]==assigned[left]:
                        return False
                else:
                    assigned[right] = 1-assigned[left]
                    todo.append(right)
    return True


def score(write,pin):
    data = load("clocks.holo",CLOCK,pin)
    check(data["original"]==PRIOR and data["policy"]==POLICY and data["outside"]==OUTSIDE and
          data["sender_proof"]==proof() and data["files"]==hashes(*FILES), "Changed handoff")
    out = {}
    _,rule,_ = recover(POLICY)
    for name,inputs,_ in bind().clock_tasks():
        rows = clock_rows(int(name[-1]))
        check(Counter(rows)==Counter(inputs), "Independent sums changed")
        record = data["tasks"][name]
        candidate = record["program"]
        item = dict(old=record["kept"],new=apply(name,candidate,rows,None,pin+name))
        if not record["kept"]:
            sample = sorted(set(rows))
            labels = sorted({x[1] for x,g,y in sample})
            direct,excess = [],0
            for m,accepted in programs(graph(sample),labels,rule):
                ok = bipartite(sample,m)
                check(accepted or not ok, "Lost binary solution")
                if ok:
                    direct.append([list(k) for k in sorted(m.items())])
                excess += int(accepted and not ok)
            check(len(direct)==record["feasible"] and len(direct)+excess==record["screened_in"]
                  and record["partitions"]==2**(len(labels)-1)
                  and bool(direct)==(candidate is not None), "Incorrect count")
            if direct:
                check(record["selected"]==direct[0],"Wrong selection")
                replay,_ = encode(sample,dict(direct[0]))
                check(replay==candidate, "Encoder changed")
            item.update(raw=apply(name,record["raw_control"],rows,None,pin+name+"raw"),
                        binary_feasible=len(direct),false_positives=excess)
        out[name] = item
        print(name,item,flush=True)
    save("clock_scores.json",dict(seal=pin,results=out),write)


if __name__=="__main__":
    phase = sys.argv.pop(1)
    check(phase in ("seal","score"),"Use seal or score")
    if phase=="seal":
        seal_programs(*cli(0))
    else:
        score(*cli(1))
