"""Challenge each local explanation with a generated family of outside placements.

FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B audit_atoll.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from itertools import combinations

from shoal import Observer


def capacity(options):
    # Repeated occurrences of the same local role need not have the
    # same private endpoints. Only the intersections inside the core
    # can rule out a continuation under the public upper bound.
    frontier = {()}
    sizes = [1]
    while frontier:
        more = set()
        for group in frontier:
            for i,mask in enumerate(options):
                if group and i<group[-1]:
                    continue
                if all((mask&options[j]).bit_count()<=1 for j in group):
                    if i in group:
                        return None,sizes
                    more.add(group+(i,))
        frontier = more
        sizes.append(len(more))
    return len(sizes)-2,sizes


def generate(parent,d,role):
    known = {i:d if i.bit_count()==1 else 1 for i in range(1,7)}
    lo,hi = parent.project(7,known,d)
    assert (lo,hi)==(0,1)
    cases = []
    for answer in range(lo,hi+1):
        counts = known|{7:answer}
        slots = []
        for atom,row in enumerate(parent.state['rules']['3'],1):
            n = sum(counts[t]*w for t,w in row)
            assert n>=0
            slots.extend([atom]*n)
        options = []
        for take in range(1<<len(slots)):
            if take.bit_count()>d:
                continue
            chosen = [s for j,s in enumerate(slots) if take>>j&1]
            if all(sum(bool(s&b) for s in chosen)==((role&b)!=0) for b in (1,2,4)):
                options.append(take)
        forced = {}
        for mask in (3,5,6):
            if role&mask==mask:
                outcomes = {int(any(take>>j&1 and s&mask==mask for j,s in enumerate(slots)))
                            for take in options}
                if len(outcomes)==1:
                    forced[str(mask)] = outcomes.pop()
        maximum,levels = capacity(options)
        cases.append(dict(slots=slots,choices=options,forced=forced,bound=maximum,
                          levels=levels,tests=1<<len(slots)))
    return cases


class Learner:
    def __init__(self,source,archive=None):
        self.parent = Observer(source)
        self.rules = {} if archive is None else archive
        self.work = Counter()

    def rule(self,d,profile):
        key = str(d)+'/'+str(profile)
        if key not in self.rules:
            cases = generate(self.parent,d,profile)
            self.rules[key] = cases
            self.work.update(new_rules=1,slot_trials=sum(c['tests'] for c in cases),
                             frontier_states=sum(sum(c['levels']) for c in cases))
        return self.rules[key]

    def inspect(self,m,d,pairs,read,chains=True,packing=True):
        triangles = [t for t in combinations(range(m),3)
                     if all(e in pairs for e in combinations(t,2))]
        index = {t:i for i,t in enumerate(triangles)}
        links = [set() for _ in range(2*len(triangles))]
        roots = {}
        for i,t in enumerate(triangles):
            profiles = {}
            for j in range(m):
                if j not in t:
                    r = sum(1<<k for k,x in enumerate(t) if tuple(sorted((x,j))) in pairs)
                    profiles.setdefault(r,[]).append(j)
            for role,bank in profiles.items():
                for b,c in enumerate(self.rule(d,role)):
                    x = 2*i+b
                    self.work['applications'] += 1
                    if not c['choices']:
                        roots[x^1] = 'single'
                        continue
                    if packing and c['bound'] is not None and len(bank)>c['bound']:
                        roots.setdefault(x^1,'group')
                    if chains:
                        for mask,y in c['forced'].items():
                            two = [v for k,v in enumerate(t) if int(mask)>>k&1]
                            for j in bank:
                                z = 2*index[tuple(sorted(two+[j]))]+y
                                links[x].add(z)
                                links[z^1].add(x^1)
        fixed = {}
        proofs = {}
        trials = []

        def reach(x):
            todo = [x]
            result = {}
            for a in todo:
                if a in result or a in fixed:
                    continue
                if a^1 in fixed or a^1 in result:
                    return None
                result[a] = 0
                todo.extend(sorted(links[a]))
            return result

        def settle(x,reason):
            queue = [(x,None)]
            for a,prev in queue:
                if a in fixed:
                    continue
                assert a^1 not in fixed
                fixed[a] = 1
                proofs[a] = (reason,0) if prev is None else ('transport',proofs[prev][1]+1)
                queue.extend((z,a) for z in sorted(links[a]))

        for x,why in roots.items():
            settle(x,why)
        while len(fixed)<len(triangles):
            best = None
            for i,t in enumerate(triangles):
                x = 2*i
                if x in fixed or x+1 in fixed:
                    continue
                a,b = reach(x),reach(x+1)
                self.work['contrasts'] += 1
                if a is None or b is None:
                    assert a is not b
                    settle(x+int(a is None),'contradiction')
                    break
                score = (min(len(a),len(b)),len(a)+len(b),-i)
                if best is None or score>best[0]:
                    best = score,t
            else:
                _,t = best
                value = read(t)
                assert value in (0,1)
                trials.append([t,value])
                settle(2*index[t]+value,'paid')
        labels = {triangles[x//2]:x%2 for x in fixed}
        return labels,trials,proofs


def inventory(m,d,pairs,labels):
    # Each intersecting pair names one endpoint. Its membership is
    # given by all triples containing it whose label is positive.
    sets = {tuple(sorted([a,b]+[j for j in range(m) if j not in (a,b)
             and labels.get(tuple(sorted((a,b,j))),0)])) for a,b in pairs}
    result = Counter(sets)
    for i in range(m):
        private = d-sum(i in row for row in sets)
        assert private>=0
        if private:
            result[(i,)] = private
    return result
