"""A witnessed disagreement can design the next physical measurement.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay_cert.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using measured contradictions to design later tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from collections import Counter,defaultdict
from math import ceil,log,log1p
from random import Random

from vantage import isolate,project

CAP = 40000
N = 48


class Exhausted(Exception):
    pass


def sample_size(bound):
    return ceil(log(0.01/13)/log1p(-1/bound))


def learn(sensor,bound,memory,seed,mode,ban=None):
    rng = Random(seed)
    shuffle = Random(seed+993)
    order = memory.get('order',list(range(N)))
    hints = memory.get('views',[])
    paid,proof = {},{}
    dead = [dict() for _ in range(N)]
    points = [0]
    basis = []
    anchors = [0]
    work = Counter()
    events = []
    model = None

    def read(x):
        if x not in paid:
            if len(paid)==CAP:
                raise Exhausted
            paid[x] = sensor(x)
        return paid[x]

    def extend(i):
        bit = 1<<i
        assert len(points)<bound and len(dead[i])==len(points)
        # For every new displacement, retain the base of an actual unequal
        # pair and which earlier instrument (if any) selected that question.
        for p in points:
            proof[p^bit] = dead[i][p]
        points.extend([bit^p for p in points])
        basis.append(i)
        events.append(dict(button=i,rank=len(basis),calls=len(paid)))

    def fit():
        where = {p:k for k,p in enumerate(points)}
        layers = {}
        for c in anchors:
            if any(c^h in where for h in layers):
                continue
            bins = defaultdict(list)
            for p in points:
                bins[read(c^p)].append(p)
            layers[c] = dict(bins)
        survey = [c^p for c in layers for p in points]
        ranked = sorted(points,key=int.bit_count)
        roles = [0]*N
        for i in order:
            bit = 1<<i
            if bit in where:
                roles[i] = where[bit]
                continue
            choices = {p for p in ranked if p not in dead[i]}
            direct = survey.copy()
            if mode=='shuffle':
                shuffle.shuffle(direct)
            j = 0
            queue = iter(ranked)
            first = second = None
            while len(choices)>1:
                if first not in choices:
                    if second in choices:
                        first,second = second,None
                    else:
                        first = next(p for p in queue if p in choices)
                if second not in choices:
                    second = next(p for p in queue if p in choices)
                delta = first^second
                parent = None
                if mode in ('direct','shuffle') or delta==ban:
                    z = direct[j]
                    j += 1
                else:
                    parent = delta
                    base,_ = proof[delta]
                    z = base^first
                    assert paid[z^first]!=paid[z^second]
                c = next(h for h in layers if z^h in where)
                offset = z^c
                bins = layers[c]
                new_read = bit^z not in paid
                actual = read(bit^z)
                good = bins.get(actual,())
                if len(good)>len(points)//2:
                    removed = {v^offset for t,vs in bins.items() if t!=actual for v in vs}
                    removed.intersection_update(choices)
                else:
                    removed = choices.difference(v^offset for v in good)
                if parent is not None:
                    assert removed
                for p in removed:
                    dead[i][p] = (z^p,parent if new_read else None)
                choices.difference_update(removed)
                work['questions'] += 1
                work['ruled_out'] += len(removed)
            if not choices:
                extend(i)
                return None
            roles[i] = where[choices.pop()]
        return dict(roles=roles,table=[paid[p] for p in points],points=points.copy())

    def challenge(m):
        def bad(x):
            return read(x)!=m['table'][project(x,m['roles'])]
        for x in paid:
            if bad(x):
                return x
        if len(points)==bound:
            return None
        for x in hints:
            if bad(x):
                return x
        for _ in range(sample_size(bound)):
            x = rng.getrandbits(N)
            work['draws'] += 1
            if bad(x):
                return x
        return None

    try:
        while True:
            candidate = fit()
            if candidate is None:
                continue
            model = candidate
            x = challenge(model)
            if x is None:
                status = 'certified' if len(points)==bound else 'sample_only'
                break
            assert len(points)<bound
            i,y,z = isolate(x,read,points,model['roles'])
            role = points[model['roles'][i]]
            assert role not in dead[i] and y^z==(1<<i)^role
            dead[i][role] = (y,None)
            anchors.append(y)
            events.append(dict(failure=x,button=i,setting=y,other=z,role=role,calls=len(paid)))
            extend(i)
    except Exhausted:
        status = 'budget'
    # Never deploy an uncertified proposal.
    next_memory = dict(order=basis+[i for i in order if i not in basis],views=anchors[1:][-4:])
    summary = dict(status=status,model=model if status=='certified' else None,
                   events=events,work=dict(work),calls=len(paid),rank=len(basis))
    return summary,paid,proof,dead,next_memory
