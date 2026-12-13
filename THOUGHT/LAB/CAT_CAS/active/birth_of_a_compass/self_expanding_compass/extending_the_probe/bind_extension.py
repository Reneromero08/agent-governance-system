"""Commit conditional requests and downstream actions for every possible observation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use failed price predictions to extend the reader's diagnostic language under a two-question allowance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees under an aggregate price interface
"""
from functools import lru_cache
from random import Random
import sys

import numpy as np

from edit_memory import (MEASURE,DECISIONS,ROOT,check,cli,digest,ident,incumbent,
                         load,reopen,save,seal)
from probe_revision import POLICIES,model,prior,size
from repair_question import cubics,ordinary
from bind_probes import coordinates,public,ports
from learn_probes import predict


def analytic(r,live,level):
    if not level:
        return [(i,i+r) for i in range(r)]
    y, = {w>>r for w in live}
    # Hold x_i*x_(i+1) off on layer i, on at layer i+1.
    return [(i,i+1,i+r,1^(y>>i&1)) for i in range(r-1)]


def graph(agent,ask,limit):
    nodes = []
    def visit(live,level):
        i = len(nodes)
        node = dict(live=live)
        nodes.append(node)
        if len(live)>agent.tie and level<limit:
            q = ask(live,level)
            if q:
                counts = agent.effect(q)
                cells = {}
                for w in live:
                    cells.setdefault(counts[w].bit_count(),[]).append(w)
                node.update(request=q,children=[[b,visit(xs,level+1)] for b,xs in sorted(cells.items())])
        return i
    visit(list(range(agent.n)),0)
    return dict(nodes=nodes)


def build(r,old,active):
    agent = model(r)
    body,program = prior()
    check(all(predict(r,f)==agent.edges for f in body["law"]["exact"]),"Competing laws")
    work = {}
    graphs = {}
    def add(key,ask,depth=2):
        before = size(agent)
        graphs[key] = graph(agent,ask,depth)
        work[key] = [a-b for a,b in zip(size(agent),before,strict=True)]

    def policy(order,style):
        def ask(live,level):
            if not level:
                return agent.repair(live,2,"extend",order)[0]
            return agent.repair(live,2 if style=="quadratic" else 3,style)[0]
        return ask

    add("active",policy(*POLICIES[active]))
    add("parent",policy(*POLICIES[incumbent()]))
    add("first",policy(*POLICIES[old]))
    add("quadratic",policy(POLICIES[active][0],"quadratic"))
    add("restart",policy(POLICIES[active][0],"restart"))
    nodes = graphs["active"]["nodes"]
    first = nodes[0]
    frozen = [first["request"],nodes[first["children"][0][1]].get("request",[])]
    add("fixed",lambda live,k:frozen[k])
    rng = Random(938000000+r)
    pool = ordinary(r)+list(cubics(r))
    random = [rng.sample(pool,r) for _ in range(2)]
    add("random",lambda live,k:random[k])
    add("analytic",lambda live,k:analytic(r,live,k))
    add("parent_full",policy(*POLICIES[incumbent()]),3)
    print("Bound",r,len(nodes),work["active"],flush=True)
    return dict(rank=r,graphs=graphs,work=work,classes=agent.n//agent.tie,
                delta=sum((i^j)&1 for i,j in agent.edges)*program[1],edge_hash=ident(agent.edges))


def source():
    return digest((ROOT/"bind_extension.py").read_bytes())


def bind(write,pin):
    row,edits = reopen(pin)
    active = edits[-1] if edits else incumbent()
    initial = edits[0] if edits else incumbent()
    blocks = [build(r,initial,active) for r in (5,6)]
    save("probes.holo",seal(MEASURE,dict(model=pin,source=source(),blocks=blocks)),write)


def requests(r):
    rng = Random(938070000+r)
    for mode in ("and","cubic","table"):
        for _ in range(4):
            if mode=="table":
                f = rng.getrandbits(4**r)
            else:
                used = {0}
                masks = []
                while len(masks)<4:
                    m = rng.randrange(1,4**r)
                    if m not in used:
                        used |= {x^m for x in used}
                        masks.append(m)
                flips = [rng.randrange(2) for _ in masks]
                f = 0
                for w in range(4**r):
                    a,b,c,d = [((m&w).bit_count()+v)&1 for m,v in zip(masks,flips,strict=True)]
                    f |= ((a&b) if mode=="and" else ((a&b&c)^d))<<w
            yield mode,f


def prices(agent,task,weight):
    y = np.array([task>>j&1 for j in range(agent.n)],dtype=np.uint8)
    xs = np.arange(agent.n)
    result = np.zeros(agent.n,dtype=np.int64)
    for a,b in agent.edges:
        result += y[xs^a]^y[xs^b]
    return (result*weight).tolist()


def responses(block,pin):
    r = block["rank"]
    agent = model(r)
    check(ident(agent.edges)==block["edge_hash"],"Different matching")
    tasks = list(requests(r))
    forecast = [prices(agent,f,prior()[1][1]) for kind,f in tasks]
    minima = []
    for row in forecast:
        low = min(row)
        minima.append((low,[j for j,z in enumerate(row) if z==low]))

    @lru_cache(None)
    def decide(family):
        replies = []
        for row,(low,indices) in zip(forecast,minima,strict=True):
            for j in indices:
                shift = j^family[0]
                if all(row[shift^w]==low for w in family):
                    replies.append([shift,low])
                    break
            else:
                replies.append(None)
        return replies

    moves = {k:[[i,decide(tuple(node["live"]))] for i,node in enumerate(g["nodes"])
             if "request" not in node] for k,g in block["graphs"].items()}
    seed = 938050000+r
    return dict(rank=r,choices=moves,blind=decide((0,)),tasks=[[k,hex(f)] for k,f in tasks],
                prices=ident(forecast),seed=seed,spec=coordinates(public(seed,r)) if r==5 else None,
                follow=ports(seed) if r==5 else None,observer=pin)


def transfer(write,pin):
    probes = load("probes.holo",MEASURE,pin)
    check(probes["source"]==source(),"Question code drift")
    reopen(probes["model"])
    offers = [responses(b,pin) for b in probes["blocks"]]
    save("choices.holo",seal(DECISIONS,dict(probes=pin,source=source(),offers=offers)),write)


if __name__=="__main__":
    stage = sys.argv.pop(1)
    {"probes":bind,"choices":transfer}[stage](*cli(1))
