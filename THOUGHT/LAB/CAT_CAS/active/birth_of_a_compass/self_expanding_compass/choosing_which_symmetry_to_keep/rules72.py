"""Fit a divisibility rule and a layout from tiny accept/reject examples.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from collections import Counter
from itertools import product


def powers(rule,e):
    a,b,c = rule
    return [max(0,min(e,a*e+b*j+c)) for j in range(1,e+1)]


def signature(g,p,e):
    return [list(Counter(x%(p**j) for x in g).values()) for j in range(1,e+1)]


def accepted(counts,p,d):
    return all(n%(p**k)==0 for layer,k in zip(counts,d,strict=True) for n in layer)


def need(g,p,e,rule):
    # Minimum q-ary population compatible with observed counts, assembled
    # from fine bins upwards. Tests use the learned divisors only.
    d = powers(rule,e)
    weights = Counter(g)
    for j in reversed(range(e)):
        parent = Counter()
        size = p**d[j]
        for r,n in weights.items():
            parent[r%(p**j)] += (n+size-1)//size*size
        weights = parent
    return sum(weights.values())


class Budget:
    # Update only the ancestor bins of the new reply. The delta at a
    # parent is the change in the rounded demand of its child.
    def __init__(self,p,e,rule):
        self.layers = [(p**(j+1),p**d,{}) for j,d in enumerate(powers(rule,e))][::-1]
        self.total = 0

    def add(self,v):
        delta = 1
        for mod,block,mass in self.layers:
            k = v%mod
            old = mass.get(k,0)
            new = old+delta
            mass[k] = new
            delta = (new+(-new)%block)-(old+(-old)%block)
            if not delta:
                break
        self.total += delta
        return self.total


def key(x,p,e,order):
    if order==0:
        return x
    if order==1:
        return -x
    digits = tuple((x//(p**j))%p for j in range(e))
    return digits if order==2 else digits[::-1]


def arrange(g,p,e,recipe):
    a,b = recipe
    source = sorted(range(len(g)),key=lambda i:key(g[i],p,e,a)) if a!=4 else range(len(g))
    target = sorted(range(len(g)),key=lambda i:key(i,p,e,b))
    out = [None]*len(g)
    for i,v in zip(source,target,strict=True):
        out[i] = v
    return out


def valid(g,z):
    q = len(g)
    return all(len({(v+s*r)%q for v,s in zip(z,g,strict=True)})==q for r in range(q))


def train(rows):
    sample = [(p,e,signature(g,p,e),label) for p,e,g,label in rows]
    scores = []
    for r in product(range(-2,3),repeat=3):
        errors = sum(accepted(counts,p,powers(r,e))!=y for p,e,counts,y in sample)
        scores.append((errors,sum(map(abs,r)),r))
    scores.sort()
    builders = []
    for recipe in product(range(5),range(4)):
        loss = sum(not valid(g,arrange(g,p,e,recipe)) for p,e,g,y in rows if y)
        builders.append((loss,recipe))
    builders.sort()
    return dict(n=len(rows),positive=sum(r[3] for r in rows),rules=len(scores),
                builders=len(builders),ranked=scores[:6],layouts=builders[:6],
                best_count=sum(s[0]==scores[0][0] for s in scores),
                plan_count=sum(s[0]==builders[0][0] for s in builders),
                rule=list(scores[0][2]),recipe=list(builders[0][1]))


if __name__=="__main__":
    import json
    import sys
    print(json.dumps(train(json.load(sys.stdin))))
