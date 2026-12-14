"""Verify the full atom action and comparison costs within the learned model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh symmetry243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter
from functools import cache
from itertools import combinations, permutations, product
from math import factorial

from blind_atoms242 import complete, transport
from bound235 import load, pins
from peel227 import mode, save, need, encoded
from reader243 import laws, relation_table, exchanges
from train243 import MODEL


def source_permutations(parts,worlds,table,reps):
    # In the complete matching space, two distinct atoms are in the same
    # part iff they never occur together. A legal renaming therefore moves
    # parts as units, then permutes inside each part independently.
    together = {pair for w in worlds for c in w for pair in combinations(c,2)}
    cross = {tuple(sorted(pair)) for a,b in combinations(parts,2) for pair in product(a,b)}
    need(together==cross,"Admissible cells do not determine the parts")
    lookup = {w:k for k,w in enumerate(worlds)}
    images = {}
    for perm in permutations(range(len(parts))):
        names = {i:j for a,b in enumerate(perm) for i,j in zip(parts[a],parts[b],strict=True)}
        image = [lookup[transport(w,names)] for w in worlds]
        bits = [table[image[a]][image[b]] for a,b in reps]
        need(len(set(bits))==len(reps),"Not a permutation of orbits")
        images[perm] = bits
    return images


def certificate(rules,target,others,reps):
    """Every query is constant on an orbit. Keep one query per elimination set."""
    effects = {}
    for bit,rep in enumerate(reps):
        mask = sum(1<<i for i in others if (rules[i]^target)&(1<<bit))
        if mask:
            effects.setdefault(mask,[*rep,bool(target&(1<<bit))])
    all_rivals = sum(1<<i for i in others)
    trials = []
    for n in range(1,len(effects)+1):
        count = 0
        for trial in combinations(effects,n):
            count += 1
            union = 0
            for m in trial:
                union |= m
            if union==all_rivals:
                return dict(length=n,queries=[effects[m] for m in trial],smaller_counts=trials)
        trials.append(count)
    raise ValueError("Indistinguishable rivals")


def search(rules,reps):
    """Exact decision depth for every rule, then simulate the frozen greedy policy."""
    probes = [sum(1<<i for i,r in enumerate(rules) if r&(1<<k)) for k in range(len(reps))]
    full = (1<<len(rules))-1
    def choices(left):
        return sorted({(abs(left.bit_count()-2*(left&q).bit_count()),k,left&q,left&~q)
                       for k,q in enumerate(probes) if left&q and left&~q})
    @cache
    def enough(left,d):
        if left.bit_count()<=1:
            return True
        if left.bit_count()>1<<d:
            return False
        return any(enough(a,d-1) and enough(b,d-1) for _,_,a,b in choices(left))
    def greedy(left,d):
        if left.bit_count()==1:
            return [d]
        _,_,a,b = choices(left)[0]
        return greedy(a,d+1)+greedy(b,d+1)
    bound = (len(rules)-1).bit_length()
    depth = next(d for d in range(bound,len(rules)) if enough(full,d))
    return dict(worst_optimal=depth,binary_bound=bound,
                greedy_histogram=sorted(Counter(greedy(full,0)).items()))


def compute():
    model = load(MODEL)["model"]
    parts = model["sources"]
    worlds = complete(parts)
    acts = exchanges(worlds)
    table,reps,sizes = relation_table(list(acts.values()))
    rules = laws(table)
    target = sum(1<<i for i in model["selected"])
    need(target in rules and model["orbit_sizes"]==sizes,"Different learner")
    images = source_permutations(parts,worlds,table,reps)
    def stabilizer(r):
        return [p for p,values in images.items()
                if all(bool(r&b)==bool(r&(1<<i)) for i,b in enumerate(values))]
    perms = stabilizer(target)
    base = 1
    for part in parts:
        base *= factorial(len(part))
    law = [i for i,r in enumerate(rules) if r!=target]
    group = [i for i in law if stabilizer(rules[i])!=perms]
    populations = [len(rules)]
    left = rules[:]
    for i,j,answer,n in model["queries"]:
        left = [r for r in left if bool(r&table[i][j])==answer]
        need(len(left)==n,"Incorrect query count")
        populations.append(n)
    need(left==[target],"Transcript does not identify the selected law")
    return dict(inputs=pins(MODEL,"symmetry243.py","blind_atoms242.py","reader243.py"),
                chain=populations,structural=base*len(images),within=base,
                preserving=base*len(perms),block_perms=perms,
                group=certificate(rules,target,group,reps),
                law=certificate(rules,target,law,reps),blind=search(rules,reps))


if __name__=="__main__":
    write = mode()
    answer = compute()
    print(answer)
    save("symmetry243.json",encoded(answer),write)
