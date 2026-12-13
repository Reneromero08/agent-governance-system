"""Bind measurement trees and subsequent decisions without receiving or inspecting a hidden origin.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from random import Random
import sys

import numpy as np

from build_questions import Model,library
from learn_probes import STRATEGIES,check,predict
from probe_memory import TREES,MOVES,cli,ident,load,reopen,save,seal
from continuation_device import coordinates,public
from issue_requests import ports


def fixed(model,questions):
    nodes = []
    target = model.n//model.classes()
    def grow(live,j):
        i = len(nodes)
        out = dict(live=live.tolist())
        nodes.append(out)
        if len(live)>target and j<len(questions):
            q = questions[j]
            prices = model.counts(q)[live]
            out.update(request=q,children=[[int(z),grow(live[prices==z],j+1)]
                                           for z in np.unique(prices)])
        return i
    grow(np.arange(model.n),0)
    return dict(nodes=nodes)


def analytic(r):
    # Control independent of the generated policy. Each lower
    # coordinate appears in one pair in each adjacent sweep.
    return [[(2,i,i+r) for i in range(r)]]+[
            [(2,i,i+1) for i in range(k,r-1,2)] for k in (0,1)]


def first_path(graph):
    branch = []
    i = 0
    while "request" in graph["nodes"][i]:
        node = graph["nodes"][i]
        branch.append(node["request"])
        i = node["children"][0][1]
    return branch


def proposals(model,policy):
    r = model.r
    active = model.build(policy,r)
    expense = dict(tables=model.evaluations,compared=model.comparisons,products=model.products)
    random = Random(926010000+r)
    terms = [term for term in library(r,2) if term[0]]
    shuffled = [random.sample(terms,r) for _ in range(r)]
    single = model.build((policy[0],policy[1],1,policy[3]),r)
    return dict(active=active,one_term=single,analytic=fixed(model,analytic(r)),
                fixed=fixed(model,first_path(active)),random=fixed(model,shuffled),
                affine=fixed(model,[[(0,i,i)] for i in range(r)])),expense


def recover(r,program,ties):
    index,weight,expression = program
    edges = predict(r,expression)
    check(all(predict(r,f)==edges for f in ties),"Competing predictions")
    return Model(r,edges),STRATEGIES[index]


def bind(write,pin):
    body,program = reopen(pin)
    check(program is not None,"No admitted observer")
    blocks = []
    for r in (4,5):
        model,policy = recover(r,program,body["law"]["exact"])
        graphs,work = proposals(model,policy)
        # These controls use the zero bill as price origin, then
        # check a public parity before allowing any calibration.
        delta = model.counts([(0,0,0)])
        check(int(delta.min())==int(delta.max()),"Different affine prices")
        print("Bound",r,len(graphs["active"]["nodes"]),work,flush=True)
        blocks.append(dict(rank=r,graphs=graphs,work=work,delta=int(delta[0])*program[1],
                           classes=model.classes(),edge_hash=ident(model.edges.tolist())))
    save("probes.holo",seal(TREES,dict(model=pin,blocks=blocks)),write)


def requests(r):
    rng = Random(926030000+r)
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


def prices(model,task,weight):
    y = np.array([task>>j&1 for j in range(model.n)],dtype=np.uint8)
    return ((y[model.permutations]^y[model.rights]).sum(axis=1)*weight).tolist()


def decide(values,family):
    # All shifts are permitted. Report only a common minimizer.
    # Returned prices are relative to the observed zero bill.
    best = min(values)
    for j,v in enumerate(values):
        if v==best:
            action = j^family[0]
            if all(values[action^x]==best for x in family):
                return [action,best]
    return None


def transfer(write,pin):
    probes = load("probes.holo",TREES,pin)
    body,program = reopen(probes["model"])
    offers = []
    for block in probes["blocks"]:
        r = block["rank"]
        model,policy = recover(r,program,body["law"]["exact"])
        check(ident(model.edges.tolist())==block["edge_hash"],"Model mismatch")
        tasks = list(requests(r))
        forecast = [prices(model,f,program[1]) for kind,f in tasks]
        # Bind every possible terminal action before the instrument
        # is executed. Origins, replies and scores never enter here.
        responses = {}
        for name,graph in block["graphs"].items():
            responses[name] = [[i,[decide(row,node["live"]) for row in forecast]]
                               for i,node in enumerate(graph["nodes"]) if "request" not in node]
        seed = 926050000+r
        offers.append(dict(rank=r,choices=responses,blind=[decide(v,[0]) for v in forecast],
                           tasks=[[mode,hex(f)] for mode,f in tasks],
                           prices=ident(forecast),seed=seed,spec=coordinates(public(seed,r)),
                           follow=ports(seed)))
    save("choices.holo",seal(MOVES,dict(probes=pin,offers=offers)),write)


if __name__=="__main__":
    stage = sys.argv.pop(1)
    {"probes":bind,"choices":transfer}[stage](*cli(1))
