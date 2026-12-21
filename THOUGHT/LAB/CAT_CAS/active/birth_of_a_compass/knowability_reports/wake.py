"""Acquire predictive coordinates on a single stream and turn them into actuators.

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


def dot(x,y):
    return sum((a*b for a,b in zip(x,y,strict=True) if a and b),Q(0))


class Basis:
    # Keep the excluded columns as well. A failed equation tells us
    # precisely which coordinates give that equation a nonzero residual.
    def __init__(self,keys):
        self.keys = keys
        self.rows = {}

    def reduce(self,row):
        v = list(row)
        for j,b in self.rows.items():
            c = v[j]
            if c:
                v = [x-c*y if y else x for x,y in zip(v,b,strict=True)]
        return v

    def add(self,row):
        v = self.reduce(row)
        for j in self.keys:
            if v[j]:
                self.rows[j] = [Q(x,v[j]) for x in v]
                return True
        return False

    def law(self,n):
        v = [Q(0)]*n
        for j,b in reversed(self.rows.items()):
            v[j] = b[-1]-dot(b[:-1],v)
        return v


def frame(y,u,d):
    row = []
    for i in range(d):
        row.append(y[-1-i])
        if i+1<d:
            row.append(u[-1-i])
    return row


def generate(rows,h,law):
    # Each new functional predicts one further unloaded output.
    # Its values on the actual evidence determine independence.
    gain,*cur = law
    n = len(rows)
    tests = Basis(range(n))
    start,drive = [],[]
    while True:
        i = len(start)
        trial = [dot(r[1:-1],cur) for r in rows]+[int(j==i) for j in range(n+1)]
        v = tests.reduce(trial)
        if not any(v[:n]):
            feedback = [-x for x in v[n:n+i]]
            return dict(feed=feedback,start=start,drive=drive,gain=gain)
        assert tests.add(trial) and i<n
        start.append(dot(cur,h))
        drive.append(cur[0]*gain+(cur[1] if len(cur)>1 else 0))
        cur = [cur[0]*p+(cur[j+2] if j+2<len(cur) else 0)
               for j,p in enumerate(law[1:])]


def step(machine,s,u):
    y = (s[0] if s else 0)+machine['gain']*u
    base = s[1:]+[dot(s,machine['feed'])] if s else []
    return [a+u*b for a,b in zip(base,machine['drive'],strict=True)],y


def steer(machine,targets):
    taps = [machine['gain']]+machine['drive']
    for i,x in enumerate(taps):
        if x:
            break
    else:
        return None,[]
    s = machine['start']
    program = []
    for value in targets:
        probe = s
        for _ in range(i+1):
            probe,y = step(machine,probe,0)
        u = Q(value-y,x)
        s,_ = step(machine,s,u)
        program.append(u)
    return i+1,program+[Q(0)]*i


def learn(d,initial,advance,prior,mode):
    u,y = [],[initial]
    rows,events,choices = [],[],[]
    keys = [0]
    full = Basis(range(2*d))
    small = Basis(keys)
    order = [j for j in prior if 0<j<2*d]
    order += [j for j in range(1,2*d) if j not in order]
    project = mode in ('live','cold')
    fixed = mode=='fixed'
    cap = (4 if fixed else 3)*d-1

    def act(a):
        u.append(a)
        y.append(advance(a))

    for _ in range(d-1):
        act(0)
    while True:
        h = frame(y,u,d)
        novel = [a for a in (0,1) if any(full.reduce([a]+h+[0])[:-1])]
        if not fixed and not novel:
            break
        if len(u)==cap:
            assert not novel
            break
        if fixed:
            a = int(len(u)==2*d-1)
        else:
            a = novel[0]
            if project:
                for proposal in novel:
                    projected = small.reduce([proposal]+h+[0])
                    if not any(projected[j] for j in keys):
                        a = proposal
                        break
            choices.append([len(u),novel,a])
        act(a)
        row = [a]+h+[y[-1]]
        independent = full.add(row)
        assert fixed or independent
        if project:
            while True:
                v = small.reduce(row)
                if any(v[j] for j in keys) or not v[-1]:
                    small.add(row)
                    break
                candidates = [j for j in order if v[j]]
                assert candidates
                j = candidates[0]
                events.append([len(u)-1,j,candidates,str(v[-1]),str(v[j])])
                keys.append(j)
                small = Basis(keys)
                for previous in rows:
                    small.add(previous)
        rows.append(row)

    law = (small if project else full).law(2*d)
    assert all(dot(r[:-1],law)==r[-1] for r in rows)
    machine = generate(rows,h,law)
    library = keys[1:]+[j for j in prior if j not in keys]
    return machine,library,dict(inputs=u,outputs=y,edits=events,choices=choices,
                                law=list(map(str,law)),rank=len(full.rows))
