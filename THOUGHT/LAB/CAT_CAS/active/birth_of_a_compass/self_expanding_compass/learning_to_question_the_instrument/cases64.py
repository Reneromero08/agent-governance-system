"""Public families. Generate no privileged frame, action tree or unique challenge answer.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from importlib.util import module_from_spec,spec_from_file_location
from itertools import combinations,permutations
from math import factorial
from random import Random
import json
from source64 import HERE,parent,pin,require
from families63 import sparse,ports,design,PORTS,GROUP,sources
from transfer61 import topology

GROUPS = HERE.parents[1]/"checking_the_instrument"/"records.jsonl"
HISTORY = "22fdae1f038741687e27be1face9e5d8e059473ec07c748c4fbd722a0176dc32"


def inputs():
    require(pin(GROUPS)==HISTORY and pin(PORTS)==GROUP,"independent sources")
    return dict(records=HISTORY,prior=sources(),reuse=parent.hashes("families63.py","instrument63.py"))


def grouping():
    # Only the partition is used. Discard all prior experiment decisions.
    groups = set()
    with GROUPS.open() as stream:
        for line in stream:
            groups.add(tuple(json.loads(line)["groups"]))
    # bench.one names each partition after a random handle permutation.
    # Close the same observed shapes under all six-handle relabelings.
    def equality(g):
        return sum(1<<p for p,(i,j) in enumerate(combinations(range(6),2)) if g[i]==g[j])
    visible = {equality(g) for g in groups}
    worlds = {equality(g) for g in groups for g in permutations(g)}
    require(len(visible)==199 and visible<=worlds,"recorded partitions")
    require(0 in worlds and len(worlds)==203,"partition family")
    return sorted(worlds)


def atlas(d):
    spec = spec_from_file_location("independent64",PORTS)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    maps = module.group(d)
    inputs = [tuple(1 if i!=j else -1 for i in range(d)) for j in range(-1,d-1)]
    W = [sum(1<<(j*d+i) for j,x in enumerate(inputs)
             for i,z in enumerate(module.act(m,x)) if z<0) for m in maps]
    require(len(set(W))==len(maps)==(1<<d)*factorial(d),"map collisions")
    return W


def present(W,n,seed):
    rng = Random(seed)
    rename = rng.sample(range(n),n)
    V = [sum(1<<j for i,j in enumerate(rename) if w>>i&1) for w in W]
    rng.shuffle(V)
    deck,attempts = design(n,set(),seed+10000)
    return V,deck,dict(rename=n*len(W),draws=attempts)


def cases():
    # Pilot deck from Reader 63. The small buckets here are not fresh data.
    for name,n,W,deck,d,c,info in ports():
        if name=="whole":
            yield "pilot",W,deck,d,c
    for size,num,limit in ((4,12,6),(5,3,8),(6,1,10)):
        U = atlas(size)
        for i in range(num):
            W,deck,cost = present(U,size*size,64153000+size*100+i)
            yield "B"+str(size),W,deck,limit,cost
    groups = grouping()
    for j in range(4):
        W,deck,cost = present(groups,15,6411000+j)
        yield "groups",W,deck,6,cost
        yield "linked",[w for w in W if w],deck,6,cost
    net = topology()
    for n in (20,21):
        for j in range(24):
            _,W,deck,_,cost,_ = sparse(net,n,11,6,64508000+n*100+j,64424100+n*100+j)
            yield "sparse",W,deck,5,cost
            yield "short",W,deck,4,cost
            # Withhold every experiment meeting a difference. The
            # forbidden pair is selected without a planted label.
            if len(W)>1:
                delta = min((v^w for v,w in combinations(W,2)),key=lambda x:(x.bit_count(),x))
                lean = [q for q in deck if not any(delta>>i&1 for i in q)]
                require(len(lean)>=5,"negative deck")
                yield "blind",W,lean,5,dict(cost,adversary=len(W)*(len(W)-1)//2)
