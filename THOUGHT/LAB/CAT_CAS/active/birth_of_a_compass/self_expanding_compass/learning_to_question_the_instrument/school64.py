"""Induce a local instrument edit and a bound on compatible families from tiny worlds.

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
from collections import Counter,defaultdict
from itertools import combinations,product
from random import Random
import sys
import json


def observe(d,b,h):
    # The absolute position and the handedness of the frame are unavailable.
    angle = (4*d-h*b)%16
    return min(angle,16-angle)


def counts(a):
    return sorted(set(sum(t*v for t,v in zip(a,s))%4 for s in product(range(2),repeat=3)))


def learn_symbols(a,b):
    vals = counts(a)
    observations = {}
    for h in (1,-1):
        table = {}
        for u,v in product(vals,repeat=2):
            delta = (u-v)%4
            reply = observe(delta,b,h)
            if reply in table and table[reply]!=delta:
                raise ValueError("unreadable relative position")
            table[reply] = delta
        observations[str(h)] = table
    positive,negative = observations.values()
    if len(positive)!=4 or set(positive)!=set(negative):
        raise ValueError("alphabet")
    reversal = [next(negative[t] for t,x in positive.items() if x==d) for d in range(4)]
    return observations,reversal


def bounds(a,b,c):
    # Distinct *sets* of records for each assignment. No numeric bound,
    # recurrence coefficients or decision tree is supplied.
    vals = counts(a)
    history = []
    for length in range(1,5):
        classes = {}
        for word in product(vals,repeat=length):
            reports = frozenset(tuple(observe(x-word[0],b,h) for x in word[1:]) for h in (1,-1))
            for r in reports:
                if classes.setdefault(r,reports)!=reports:
                    raise ValueError("overlapping outcomes")
            c["calibration_words"] += 1
        sizes = list(map(len,set(classes.values())))
        history.append([len(sizes),sum(s>1 for s in sizes),len(classes)])
    fits = []
    for r,t in product(range(-9,10),repeat=2):
        c["proposed_rules"] += 1
        if all(row[j]==r*history[k-1][j]+t*history[k-2][j]
               for k,row in enumerate(history) if k>=2 for j in range(3)):
            fits.append([r,t])
    if len(fits)!=1:
        raise ValueError("nonunique rule")
    return dict(history=history,coeff=fits[0])


def mutations(a):
    # One change to any coefficient. The original action remains available.
    return [a[:i]+[value]+a[i+1:] for i in range(3) for value in range(1,4) if value!=a[i]]


def generate(seed):
    rng = Random(seed)
    for j in range(32):
        n = 5+j%2
        deck = [rng.sample(q,3) for q in combinations(range(n),3)]
        rng.shuffle(deck)
        yield n,deck


def score(a,b,seed,c,frames=(1,-1)):
    alternatives = [a]+mutations(a)
    cost = [[0]*4 for _ in alternatives]
    witnesses = []
    for n,deck in generate(seed):
        def value(w,q,m):
            c["weighted_triples"] += 1
            return sum(z*((w>>i)&1) for i,z in zip(q,m))
        groups = defaultdict(list)
        anchor = []
        for w in range(1<<n):
            anchor.append(value(w,deck[0],a))
            columns = [value(w,q,a)-anchor[w] for q in deck[1:]]
            for h in frames:
                groups[tuple(observe(d,b,h) for d in columns)].append([w,h])
                c["old_observations"] += len(columns)
        conflicts = [(l,r) for g in groups.values() for l,r in combinations(g,2)]
        c["families"] += 1
        c["conflicts"] += len(conflicts)
        c["different"] += sum(l[0]!=r[0] for l,r in conflicts)
        if conflicts:
            witnesses.append([n,deck,conflicts[0]])
        for index,m in enumerate(alternatives):
            for (x,h),(y,g) in conflicts:
                wins = 0
                for q in deck[1:]:
                    u,v = value(x,q,m)-anchor[x],value(y,q,m)-anchor[y]
                    wins += observe(u,b,h)!=observe(v,b,g)
                    c["challenger_pairs"] += 1
                target = int(x==y)
                cost[index][target] += int(not wins)
                cost[index][2+target] += len(deck)-1-wins
    choose = min(range(len(cost)),key=lambda i:(cost[i],i))
    return dict(seed=seed,costs=cost,examples=witnesses,code=choose,edit=alternatives[choose])


def learn(parent):
    a,b = parent
    c = Counter()
    symbols,flip = learn_symbols(a,b)
    bound = bounds(a,b,c)
    challenge = score(a,b,64071172,c)
    alt = Counter()
    naive = score(a,b,64071172,alt,(1,))
    return dict(ancestor=parent,symbols=symbols,flip=flip,capacity=bound,
                proposal=challenge,work=c,naive=naive,naive_work=alt)


if __name__=="__main__":
    print(json.dumps(learn(json.load(sys.stdin))))
