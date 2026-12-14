"""Reduce the prior using only the first layer, then count role-preserving bindings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import defaultdict
from itertools import combinations, permutations, product
from math import comb, perm

from compass_reliable import Planner
from partial242 import FIRST
from peel227 import need
from prior_codec242 import fit,rank_set,unrank_set
from stream242 import oracle


def viable(rule):
    ids,*_ = rule
    p=Planner([rule])
    full=frozenset(ids)
    out={full}
    for size in range(len(ids)-1,-1,-1):
        for sub in combinations(ids,size):
            s=frozenset(sub)
            if p.allowed(0,s) and any(s|{i} in out for i in full-s):
                out.add(s)
    return out


def vetoes(rules):
    return {pair for rule in rules for L in [viable(rule)]
            for pair in combinations(rule[0],2) if frozenset(pair) not in L}


def protect(rule,reduced):
    ids,paths,hidden,bridges = rule
    checks = [(t,[(t[0],t[1]),(t[0],t[2])]) for t in hidden]
    checks.extend((t,pairs) for t,deps,pairs in bridges if pairs)
    allowed = [(frozenset(r[0]),viable(r)) for r in reduced]
    checked = 0
    for size in range(3,len(ids)+1):
        for sub in combinations(ids,size):
            active = frozenset(sub)
            if any((active & labels) not in family for labels,family in allowed):
                continue
            checked += 1
            groups = oracle(active,paths)
            for t,pairs in checks:
                if active.issuperset(t) and any(j not in groups[i] for i,j in pairs):
                    return 0
    return checked


def learn(n,boxes):
    """No visits to a later site, optimum cost table, or prior schedule."""
    original = fit(n,boxes)
    blocked = vetoes(original)
    selected = set()
    required = set().union(*blocked)
    third = {}
    for ids,paths,hidden,bridges in original:
        for t in list(hidden)+[t for t,deps,_ in bridges if deps]:
            for i in t:
                pair = tuple(sorted(set(t)-{i}))
                if pair not in blocked and i not in required:
                    required.add(i)
                    third[i] = pair
    counts = []
    for rule in original:
        group = set(rule[0])
        base = group & required
        optional = sorted(group-base,reverse=True)
        target = {t for t in blocked if set(t)<=group}
        if not base:
            continue
        for take in range(len(optional)+1):
            for extra in combinations(optional,take):
                trial = base | set(extra)
                reduced = fit(n,{i:boxes[i] for i in trial})
                if vetoes(reduced)!=target:
                    continue
                count = protect(rule,reduced)
                if count:
                    selected.update(trial)
                    counts.append([len(group),len(trial),count])
                    break
            else:
                continue
            break
        else:
            raise ValueError("No adequate restriction")
    return selected,blocked,third,counts


def automorphisms(group,family):
    classes = defaultdict(list)
    for i in sorted(group):
        freq = tuple(sum(i in s for s in family if len(s)==k) for k in range(1,len(group)+1))
        classes[i>=FIRST,freq].append(i)
    cells = list(classes.values())
    out = []
    for permuted in product(*(permutations(v) for v in cells)):
        f = {i:j for g,h in zip(cells,permuted) for i,j in zip(g,h)}
        if all(frozenset(f[i] for i in s) in family for s in family):
            out.append({i:j for i,j in f.items() if i!=j})
    return out


def orbit(ids,divisor,n):
    old = sum(i<FIRST for i in ids)
    new = len(ids)-old
    total = perm(FIRST,old)*perm(n-FIRST,new)
    need(divisor and total%divisor==0,"Nonintegral orbit")
    return dict(old=old,new=new,symmetries=divisor,states=total//divisor,
                bits=(total//divisor-1).bit_length())


def binding(n,rules):
    # Each factor is recognizable in the global relation. Join coordinates
    # when flipping either alone stays valid but flipping both does not.
    signatures = set()
    labels = set()
    swaps = []
    for rule in rules:
        ids = rule[0]
        family = viable(rule)
        parts = {i:{i} for i in ids}
        for i,j in combinations(ids,2):
            if any(s^{i} in family and s^{j} in family and s^{i,j} not in family
                   for s in family):
                merged = parts[i]|parts[j]
                for v in merged:
                    parts[v] = merged
        need(parts[ids[0]]==set(ids) and not labels.intersection(ids),"Noncanonical block")
        labels.update(ids)
        sig = len(ids),len(family)
        need(sig not in signatures,"Potential block exchange")
        signatures.add(sig)
        autos = automorphisms(ids,family)
        pairs = [tuple(sorted(f)) for f in autos if len(f)==2]
        need(len(autos)==2**len(pairs) and len(set().union(*pairs))==2*len(pairs),
             "Symmetries are not independent swaps")
        swaps.extend(pairs)
    veto = set(map(frozenset,vetoes(rules)))
    vertices = set().union(*veto)
    v = orbit(vertices,len(automorphisms(vertices,veto)),n)
    policy = orbit(labels,2**len(swaps),n)
    return dict(veto=v,policy=policy,swaps=swaps,signatures=sorted(signatures))


def relabel(rules,names):
    """Map every ID in the record, preserving the role and tuple structure."""
    def rename(x):
        if isinstance(x,(list,tuple)):
            return [rename(v) for v in x]
        need((x<FIRST)==(names[x]<FIRST),"Role swap")
        return names[x]
    return rename(rules)


def slots(n,template):
    """Assign the unordered twin pairs first, then the remaining singletons."""
    info = binding(n,template)
    used = set()
    for i,j in info["swaps"]:
        used.update((i,j))
        yield (i,j)
    for ids,*_ in template:
        for i in sorted(ids):
            if i not in used:
                yield (i,)


def shared_word(n,template,names):
    pools = [list(range(FIRST)),list(range(FIRST,n))]
    word = 0
    for group in slots(n,template):
        pool = pools[int(group[0]>=FIRST)]
        indices = [pool.index(names[i]) for i in group]
        word = word*comb(len(pool),len(group))+rank_set(len(pool),indices)
        for i in group:
            pool.remove(names[i])
    return word


def unpack_word(n,template,word):
    pools = [list(range(FIRST)),list(range(FIRST,n))]
    scale = binding(n,template)["policy"]["states"]
    need(0<=word<scale,"Unknown binding")
    names = {}
    for group in slots(n,template):
        pool = pools[int(group[0]>=FIRST)]
        scale //= comb(len(pool),len(group))
        which,word = divmod(word,scale)
        indices = unrank_set(len(pool),len(group),which)
        for key,j in zip(group,indices,strict=True):
            names[key] = pool[j]
        for j in reversed(indices):
            pool.pop(j)
    need(scale==1 and not word,"Binding length")
    return relabel(template,names)


def anonymous(rules):
    # The abstract slot numbers have no physical identity. Fix this one
    # template for all subsequent permutations, including the test controls.
    ids = [i for group,*_ in rules for i in group]
    names = {k:i for k,i in enumerate(i for i in ids if i<FIRST)}
    names.update({k:i for k,i in enumerate((i for i in ids if i>=FIRST),FIRST)})
    return relabel(rules,{i:k for k,i in names.items()}),names
