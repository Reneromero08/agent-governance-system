"""Choose a sensing law before making any search tree for the current case.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from instrument63 import index,design,matrix,BINARY
from school63 import study

FIELDS = ("size","varying","distinct","affine_rank","min_dist","max_dist",
          "complement_pairs","minority_load","singles","max_cut","pair_energy",
          "available","binary_loss","phase_loss","new_loss","best_first","best_ties")


def observe(W,n,deck,law,c):
    # Compare full response words under the available questions.
    # This sees every simulated row but builds no decision tree.
    facts = features(W,n)
    h = len(W)
    c.update(pair_tests=h*(h-1)//2,columns=h*n)
    loss = []
    for arm in (BINARY,0,law):
        data = matrix(W,deck,arm,c)
        if arm==BINARY:
            heights = data.sum(axis=0)
            imbalances = abs(2*heights-h)
            least = int(imbalances.min())
            ties = int((imbalances==least).sum())
            keys = {row.tobytes() for row in data}
        else:
            relative = (data-data[:,:1])%4
            if arm==0:
                keys = {min(row.tobytes(),((-row)%4).tobytes()) for row in relative}
            else:
                keys = {row.tobytes() for row in relative}
        loss.append(h-len(keys))
    return facts+[len(deck),*loss,least,ties]


def features(W,n):
    # All features are invariant under renaming sites and ordering worlds.
    full = (1<<len(W))-1
    cols = [sum(((w>>j)&1)<<i for i,w in enumerate(W)) for j in range(n)]
    cuts = [min(x.bit_count(),len(W)-x.bit_count()) for x in cols]
    rank = {}
    for x in W:
        x ^= W[0]
        while x and x.bit_length() in rank:
            x ^= rank[x.bit_length()]
        if x:
            rank[x.bit_length()] = x
    hist = Counter((x^y).bit_count() for x,y in combinations(W,2))
    return [len(W),sum(v>0 for v in cuts),len({min(x,full^x) for x in cols}),len(rank),
            min(hist,default=0),max(hist,default=0),hist[n],sum(cuts),cuts.count(1),max(cuts),
            sum(d*d*v for d,v in hist.items())]


def pick(tree,x):
    while len(tree)>1:
        j,a,left,right = tree
        tree = left if x[j]<=a else right
    return tree[0]


def train(examples,features_allowed,arms):
    # Lexicographic empirical risk. Only split when a rule improves
    # on the best fixed action. Ties use shallower, cheaper policies.
    def build(rows):
        def evaluate(entries):
            return min((tuple(sum(r[1][a][j] for r in entries) for j in range(4)),a)
                       for a in arms)
        (risk,action) = evaluate(rows)
        decision = None
        for j in features_allowed:
            order = sorted(rows,key=lambda r:r[0][j])
            totals = {a:[sum(r[1][a][g] for r in rows) for g in range(4)] for a in arms}
            left = {a:[0]*4 for a in arms}
            for i,(x,cost) in enumerate(order[:-1]):
                for a in arms:
                    for g,v in enumerate(cost[a]):
                        left[a][g] += v
                if x[j]==order[i+1][0][j]:
                    continue
                low = min(tuple(left[a]) for a in arms)
                high = min(tuple(u-v for u,v in zip(totals[a],left[a])) for a in arms)
                val = tuple(u+v for u,v in zip(low,high))
                if val<risk:
                    decision = (j,x[j],order[:i+1],order[i+1:])
                    risk = val
        if decision is None:
            return [action]
        j,t,L,R = decision
        return [j,t,build(L),build(R)]
    return build(examples)


def fee(tree,arm):
    if tree is None:
        return [1,0,0,0]
    def depth(t):
        return 0 if len(t)==1 else 1+max(map(depth,t[1].values()))
    return [0,int(arm>0),depth(tree),int(arm!=BINARY)]


def practice(i):
    # Self-generated families, with no openings or diagrams taken from
    # any test. Practice includes sparse, dense and complementary rows.
    r = Random(63119000+i)
    n = r.randrange(10,17)
    h = r.randrange(3,61)
    kind = i%4
    W = set()
    if kind==0:
        W.update(r.sample(range(1<<n),h))
    elif kind==1:
        for x in r.sample(range(1<<(n-1)),h//2):
            W.update((x,x^((1<<n)-1)))
    elif kind==2:
        sites = r.sample(range(n),r.randrange(6,n+1))
        for x in r.sample(range(1<<len(sites)),h):
            W.add(sum(1<<j for k,j in enumerate(sites) if x>>k&1))
    else:
        while len(W)<h:
            W.add(sum(1<<j for j in r.sample(range(n),r.randrange(1,5))))
    return n,sorted(W)


def learn():
    law = study()["code"]
    arms = [BINARY,0,law]
    samples = []
    environment = []
    counts = Counter()
    for i in range(192):
        n,W = practice(i)
        x = features(W,n)
        rng = Random(6374342+i)
        perm = rng.sample(range(n),n)
        shuffled = [sum(((w>>j)&1)<<p for j,p in enumerate(perm)) for w in reversed(W)]
        if x!=features(shuffled,n):
            raise AssertionError("presentation")
        deck,draws = design(n,set(),6316000+i)
        counts.update(games=1,generated=len(W),pair_tests=len(W)*(len(W)-1)//2,draws=draws)
        labels = {}
        for arm in arms:
            tree,c = index(W,deck,arm,5 if arm==BINARY else 4,3)
            counts.update(c)
            labels[arm] = fee(tree,arm)
        samples.append((x,labels))
        environment.append((n,W,deck))
    def policy(inputs,allowed,choices):
        t = train(inputs,allowed,choices)
        decisions = [pick(t,x) for x,c in samples]
        return dict(tree=t,decisions=dict(Counter(map(str,decisions))),
                    failures=sum(c[a][0] for a,(x,c) in zip(decisions,samples)))
    raw = policy(samples,range(11),arms)
    empirical = raw["tree"]
    history = []
    for i,(n,W,deck) in enumerate(environment):
        x,labels = samples[i]
        x = observe(W,n,deck,law,counts)
        samples[i] = x,labels
        a = pick(empirical,x)
        if labels[a][0]:
            continue
        # Shrink the question language until the incumbent fails.
        # Record the last working prefix and first broken one.
        previous = None
        for size in range(len(deck)//2,4,-max(1,len(deck)//8)):
            current = deck[:size]
            tree,work = index(W,current,a,5 if a==BINARY else 4,3)
            counts.update(work)
            if tree is not None:
                previous = size
                continue
            for prefix in ([previous,size] if previous else [size]):
                measures = {}
                for action in arms:
                    plan,work = index(W,deck[:prefix],action,5 if action==BINARY else 4,3)
                    counts.update(work)
                    measures[action] = fee(plan,action)
                counts["exercises"] += 1
                samples.append((observe(W,n,deck[:prefix],law,counts),measures))
                history.append([i,prefix,a,[b for b in arms if not measures[b][0]]])
            break
    mixed = [c for x,c in samples]
    Random(6386321).shuffle(mixed)
    features_allowed = range(len(FIELDS))
    return dict(law=law,fields=FIELDS,work=counts,initial=raw,history=history,
                adaptive=policy(samples,features_allowed,arms),
                count=policy(samples,[0],arms),
                old=policy(samples,features_allowed,arms[:2]),
                shuffled=policy([(x,c) for (x,_),c in zip(samples,mixed)],features_allowed,arms),
                lessons=[[x,[c[a] for a in arms]] for x,c in samples])


if __name__=="__main__":
    if sys.stdin.read().strip()!="[]":
        raise ValueError("no external lessons")
    print(json.dumps(learn()))
