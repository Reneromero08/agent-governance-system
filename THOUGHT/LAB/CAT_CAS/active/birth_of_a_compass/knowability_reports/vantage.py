"""Recover a missing viewpoint by isolating the first unexplained switch effect.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_vantage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating new viewpoints from violated predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from collections import Counter
from random import Random


class Limit(Exception):
    pass


def project(x,roles):
    z = 0
    while x:
        bit = x & -x
        z ^= roles[bit.bit_length()-1]
        x ^= bit
    return z


def fit(n,read,points,views,work):
    """Match every button to a translation. Extend on a refuted fit."""
    while True:
        table = [tuple(read(x^c) for c in views) for x in points]
        buckets = {}
        for j,y in enumerate(table):
            buckets.setdefault(y,[]).append(j)
        roles = []
        for i in range(n):
            bit = 1<<i
            # Keep all possible shifts until disproved. At most one can
            # survive, since the installed response vectors separate shifts.
            valid = buckets.get(tuple(read(bit^c) for c in views),[])
            for j in range(1,len(points)):
                if not valid:
                    break
                y = tuple(read(bit^points[j]^c) for c in views)
                work['comparisons'] += len(valid)
                valid = [v for v in valid if table[v^j]==y]
            if not valid:
                if len(points)>=4096:
                    raise Limit('directions')
                points += [p^bit for p in points]
                work['extensions'] += 1
                break
            assert len(valid)==1
            roles.append(valid[0])
        else:
            return roles,[t[0] for t in table]


def isolate(query,read,points,roles):
    # Each step replaces one pressed button by its predicted representative.
    moves = [(i, (1<<i)^points[v]) for i,v in enumerate(roles)
             if (query>>i)&1 and 1<<i!=points[v]]
    low,high = 0,len(moves)
    left,right = query,points[project(query,roles)]
    assert high and read(left)!=read(right)
    while high-low>1:
        mid = (low+high)//2
        y = left
        for k in range(low,mid):
            y ^= moves[k][1]
        if read(y)!=read(left):
            right,high = y,mid
        else:
            left,low = y,mid
    i,d = moves[low]
    assert left^right==d and read(left)!=read(right)
    return i,left,right


def learn(n,sensor,seed,mode='live',memory=(),ban=None,full=False):
    challenge = Random(seed)
    fallback = Random(seed+600)
    paid = {}
    work = Counter()
    points = [0]
    views = list(dict.fromkeys([0,*memory]))
    events = []
    model = None

    def read(x):
        if x not in paid:
            if len(paid)>=100000:
                raise Limit('settings')
            paid[x] = sensor(x)
        return paid[x]

    def challenge_model():
        for x,y in paid.items():
            if table[project(x,roles)]!=y:
                return x
        if full:
            for x in range(1<<n):
                if table[project(x,roles)]!=read(x):
                    return x
        else:
            for _ in range(128):
                x = challenge.getrandbits(n)
                work['challenges'] += 1
                if table[project(x,roles)]!=read(x):
                    return x
        return None

    def allowed(c):
        return all((c^v) not in points for v in views) and (
            ban is None or (c^ban) not in points)

    try:
        while True:
            roles,table = fit(n,read,points,views,work)
            model = dict(roles=roles,table=table,points=points.copy())
            if events:
                events[-1]['after'] = len(points)
                if events[-1]['kind']=='localized':
                    assert len(points)>events[-1]['before']
            x = challenge_model()
            if x is None:
                stop = 'scan' if full else 'sample'
                break
            if mode=='zero':
                stop = 'unanswered'
                break
            if len(views)>=17:
                raise Limit('contexts')
            event = dict(before=len(points),query=x,spent=len(paid),pred=table[project(x,roles)],
                         observed=paid[x],basis=points.copy(),prior=views.copy())
            c = None
            if mode in ('live','cold','rename'):
                i,y,z = isolate(x,read,points,roles)
                if allowed(y):
                    c = y
                    event.update(kind='localized',button=i,mate=z,role=points[roles[i]])
                else:
                    assert ban is not None
            elif mode=='whole' and allowed(x):
                c = x
                event['kind'] = 'whole'
            if c is None:
                for _ in range(256):
                    c = fallback.getrandbits(n)
                    if allowed(c):
                        break
                else:
                    raise Limit('no fresh view')
                event['kind'] = 'random'
            views.append(c)
            event['context'] = c
            events.append(event)
    except Limit as e:
        stop = str(e)
    return dict(status=stop,work=dict(work),views=views,events=events,model=model),paid
