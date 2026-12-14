"""Resolve the two early hypotheses from an older verdict. No Study 242 outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh archive_rule242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from hashlib import sha256
from itertools import combinations
import json
import subprocess
import sys

from blind_atoms242 import (automorphisms, candidates, orbits, pack, pushed,
                            systems, complete, local_actions, decision)
from largest_group242 import cayley, cosets, solve
from mask_atoms242 import BASE, MODEL, KEY, names, anonymize

PRIOR = "extend240.json"
FINAL = "symmetry_model242.json"


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def alternatives(packet):
    records = sorted(map(pack,packet["bags"]))
    parts, = systems(records)
    worlds = complete(parts)
    ids = [worlds.index(t) for t in records]
    labels = {tuple(sorted((ids[a],ids[b]))):flag for a,b,flag in packet["comparisons"]}
    return worlds,labels


def offers(worlds,code,rows):
    """Restrict to records where each assignment proposes a distinct target.
    A clear answer then implies every pair has different messages. This adapter
    uses only feasibility and the target identity, never a recorder verdict.
    """
    index = {w:i for i,w in enumerate(worlds)}
    for rank,row in rows.items():
        links = [(p,u) for p,words in row["links"] for u, in words]
        if len({p for p,u in links})==len(links):
            yield int(rank),sorted(index[anonymize(a,code)] for a in links)


def choose(options,models):
    # Prefer the fewest possible assignments, then original archive order.
    requests = []
    for rank,ids in options:
        pairs = set(combinations(ids,2))
        votes = [not rule.isdisjoint(pairs) for rule in models]
        if len(set(votes))>1:
            requests.append((len(ids),rank,ids,votes))
    require(requests,"No separating archived record")
    _,rank,ids,votes = min(requests)
    return dict(separators=len(requests),rank=rank,ids=ids,predictions=votes)


def certificate(target,others,pool):
    """Smallest set of equality labels that distinguishes the target.
    Columns with identical eliminated competitors are interchangeable.
    """
    eliminate = {}
    for p in sorted(pool):
        mask = sum(1<<i for i,r in enumerate(others) if (p in r)!=(p in target))
        if mask:
            eliminate.setdefault(mask,p)
    goal = (1<<len(others))-1
    for size in range(1,len(eliminate)+1):
        for choice in combinations(eliminate,size):
            excluded = 0
            for m in choice:
                excluded |= m
            if excluded==goal:
                return [(eliminate[m],eliminate[m] in target) for m in choice]
    raise ValueError("Indistinguishable rival")


def constraints(rule,known):
    return all((p in rule)==b for p,b in known.items())


def symmetries(rule,maps):
    return frozenset(m for m,f in maps.items() if all(pushed(p,f) in rule for p in rule))


def catalog(maps,pairs,depth):
    """All equivalences with a symmetry subgroup of at least the winning size."""
    elements,step,orders = cayley(maps)
    n = len(next(iter(maps.values())))
    classes,counts = set(),[]
    for i in range(1,depth+1):
        for h in cosets(step,orders,i):
            families = orbits(pairs,[maps[elements[j]] for j in h])
            rules = candidates(n,families,{})
            classes.update(rules)
            counts.append([i,len(families),len(rules)])
    return sorted(classes,key=lambda r:(len(r),sorted(r))),counts


def choose_rule(packet,reject):
    worlds,labels = alternatives(packet)
    pairs = tuple(combinations(range(len(worlds)),2))
    require(not any(labels.get(p) for p in reject),"Contradictory evidence")
    known = labels | {p:False for p in reject}
    independent = solve(packet,reject)
    require(len(independent["survivors"])==1,"No unique largest action")
    best, = independent["survivors"]
    maps = automorphisms(worlds)
    rules,counts = catalog(maps,pairs,independent["search"][-1]["index"])
    previous = [r for r in rules if constraints(r,labels)]
    viable = [r for r in previous if constraints(r,known)]
    require(len(viable)==1,"Message rule still unresolved")
    target, = viable
    action = symmetries(target,maps)
    require(action==set(best["maps"]) and target==set(best["edges"]),"Action mismatch")

    # Independent cross-check against the locality hypothesis after selection.
    _,local = local_actions(maps)
    local_rules = candidates(len(worlds),orbits(pairs,local.values()),{})
    require(rules==local_rules,"Hypothesis spaces differ")
    families = {r:symmetries(r,maps) for r in rules}
    teach = {}
    for task,others in (("action",[r for r in rules if families[r]!=action]),
                        ("equality",[r for r in rules if r!=target])):
        optimal = certificate(target,others,pairs)
        archive = certificate(target,others,known)
        require(len(optimal)==len(archive),"Global certificate unavailable in archive")
        teach[task] = dict(size=len(optimal),example=archive,
                           competitors=[rules.index(r) for r in others])
    # This minimax cost answers a different question from teaching a target.
    policy = decision(rules,pairs,pairs)
    return dict(search=independent["search"],generators=independent["generators"],
                subgroup_catalog=counts,model_sizes=list(map(len,rules)),
                previous=[len(r) for r in previous],survivors=len(viable),
                selected=sorted(target),stabilizer=len(action),certificate=teach,
                minimax_depth=policy["depth"],all_rules=[sorted(r) for r in rules])


def train():
    subprocess.run([sys.executable,"-B","mask_atoms242.py","--check"],check=True)
    earlier = json.loads((BASE/MODEL).read_bytes())
    packet,local = earlier["packet"],earlier["inference"]
    worlds,_ = alternatives(packet)
    bank = json.loads((BASE/PRIOR).read_bytes())["records"]["single"]
    rows = bank["ambiguous"]
    request = choose(offers(worlds,names(KEY),rows),
                     [set(map(tuple,m)) for m in local["models"]])
    rank = request["rank"]
    verdict = "split" in rows[str(rank)]["failures"]
    require(verdict is False,"A positive verdict would require a disjunctive constraint")
    reject = set(combinations(request["ids"],2))
    result = choose_rule(packet,reject)
    require(set(result["selected"])==set(map(tuple,local["fitted"])),"Local disagreement")
    triple = next(t for i,t in enumerate(t for t in combinations(range(64),3)
                                        if t[0]<32<=t[-1]) if i==rank)
    return dict(request=request,verdict=verdict,pool=bank["n"],triple=triple,rule=result,
                inputs={f:sha256((BASE/f).read_bytes()).hexdigest() for f in
                        (PRIOR,MODEL,"largest_group242.py","archive_rule242.py",
                         "mask_atoms242.py","blind_atoms242.py")})


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = cli.parse_args()
    data = train()
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
    if args.write:
        with (BASE/FINAL).open("xb") as out:
            out.write(raw)
    require((BASE/FINAL).read_bytes()==raw,"Changed final rule")
    print(sha256(raw).hexdigest())
    print(data["request"],data["triple"],data["verdict"])
    print(data["rule"]["search"],data["rule"]["certificate"])
