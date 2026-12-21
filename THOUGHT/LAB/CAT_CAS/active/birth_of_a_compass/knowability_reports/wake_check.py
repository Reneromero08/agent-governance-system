"""Hidden linear dynamics and an independent reachable-space controller audit.

FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim
"""
from fractions import Fraction as Q
from random import Random


BOUNDS = (1,2,3,4,6,9,14,21)


def devices():
    for d in BOUNDS:
        unit = [1]+[0]*(d-1)
        zero = [0]*d
        delay = [[int(i+1==j) for j in range(d)] for i in range(d)]
        yield d,'delay',(delay,unit[::-1],unit,zero)
        yield d,'silent',(delay[:-1]+[unit],zero,unit,unit)
        rng = Random(421400+d)
        for j in range(6):
            n = d if j%2 else rng.randint(1,d)
            def row():
                return [rng.randint(-1,1) for _ in range(n)]
            yield d,'random'+str(j),([row() for _ in range(n)],row(),row(),row())


def mul(v,w):
    return sum(x*y for x,y in zip(v,w,strict=True))


def move(plant,x,u):
    a,b,c,_ = plant
    z = [mul(row,x)+k*u for row,k in zip(a,b,strict=True)]
    return z,mul(c,z)


class Plant:
    def __init__(self,plant):
        self.plant = plant
        self.x = plant[-1]
        self.start = mul(plant[2],self.x)
        self.bytes = 0

    def advance(self,a):
        assert a in (0,1)
        self.x,y = move(self.plant,self.x,a)
        # Carry each sensor response through restored, occupied bytes.
        raw = str(y).encode('ascii')
        loan = bytearray([137]*len(raw))
        for j,v in enumerate(raw):
            loan[j] ^= v
        out = bytes(v^137 for v in loan)
        for j,v in enumerate(out):
            loan[j] ^= v
        assert loan==bytes([137]*len(raw))
        self.bytes += len(raw)
        return int(out)


def independent(v,basis):
    # Fraction-free cross multiplication, content removed at each pivot.
    from math import gcd,lcm
    scale = lcm(*(Q(z).denominator for z in v))
    v = [int(z*scale) for z in v]
    for b in basis:
        i = next(i for i,z in enumerate(b) if z)
        if v[i]:
            v = [z*b[i]-v[i]*t for z,t in zip(v,b,strict=True)]
            g = gcd(*v)
            if g:
                v = [z//g for z in v]
    if any(v):
        basis.append(v)
        return True
    return False


def acquire(plant,inputs):
    x = plant[3]
    states = [x]
    ys = [mul(plant[2],x)]
    for u in inputs:
        x,y = move(plant,x,u)
        states.append(x)
        ys.append(y)
    return states,ys


def audit(plant,d,trace,machine,lead,commands,targets):
    states,ys = acquire(plant,trace['inputs'])
    assert ys==trace['outputs']
    n = len(plant[0])
    r = len(machine['start'])
    assert len(machine['feed'])==len(machine['drive'])==r
    # Free future forecasts from each visited state. Their rank lower
    # bounds any homogeneous linear memory valid at all these starts.
    profiles = []
    for x in states[d-1:]:
        v = []
        for _ in range(n):
            x,y = move(plant,x,0)
            v.append(y)
        independent(v,profiles)
    assert len(profiles)==r
    # Difference between the true and predicted sensor is linear on
    # the joint state. Close both terminal and input orbits at dependence.
    b = plant[1]
    assert mul(plant[2],b)==machine['gain']
    queue = [(states[-1],machine['start']),(b,machine['drive'])]
    reached = []
    for x,s in queue:
        if not independent(x+s,reached):
            continue
        x,y = move(plant,x,0)
        assert y==(s[0] if s else 0)
        queue.append((x,s[1:]+[mul(machine['feed'],s)] if s else []))
    x = b
    earliest = None
    for t in range(1,n+1):
        if mul(plant[2],x):
            earliest = t
            break
        x,_ = move(plant,x,0)
    assert earliest==lead
    if lead:
        x = states[-1]
        actual = []
        for u in commands:
            x,y = move(plant,x,u)
            actual.append(y)
        assert actual[lead-1:]==targets
    else:
        assert commands==[]
    return len(reached)


def rank_on(plant,d,inputs):
    _,ys = acquire(plant,inputs)
    basis = []
    for t in range(d-1,len(inputs)):
        independent(ys[t+1-d:t+1]+inputs[t+1-d:t+1],basis)
    return len(basis)
