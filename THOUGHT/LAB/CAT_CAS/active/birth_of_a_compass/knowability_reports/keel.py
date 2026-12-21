"""Choose what to challenge on the surviving space of legal experiments.

FRAME: readout
OFF-FRAME: choosing which remembered experimental permissions to challenge
CARRIER: catalytic_tape
REPRO: python3 -B audit_keel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring knowledge across silent changes of frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software instrument, no hardware claim
"""
from fractions import Fraction as Q
from quay import Space, axes, kernel, primitive, solve, total


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def combine(w,rows):
    return [dot(w,col) for col in zip(*rows,strict=True)]


def frame(n,equations):
    prior = Space(equations)
    assert len(prior.rows)==n*n
    fields = [prior.ask(v,y,None) for v in axes(n) for y in axes(n)]
    return [fields[i:i+n] for i in range(0,n*n,n)]


def project(basis,witnesses,field):
    transform = kernel(axes(len(basis)),[[x] for x in field])
    assert len(transform)==len(basis)-1
    after = []
    for row in transform:
        raw = combine(row,basis)
        v = primitive(raw)
        j = next(i for i,x in enumerate(v) if x)
        after.append(v)
        row[:] = [x*Q(v[j],raw[j]) for x in row]
    projected = Space()
    for old in witnesses.rows.values():
        projected.add(primitive([dot(t,old) for t in transform]))
    return after,projected


def discover(g,r,launch,read,mode,carry):
    n = len(g)
    basis = axes(n)
    evidence = Space()
    count = 0
    commands,replies,steps = [],[],[]
    while basis:
        u = basis[0]
        y = launch(u)
        if y is None:
            return dict(status='collision',steps=steps)
        commands.append(u)
        replies.append(y)
        d = len(basis)
        if d==1:
            break
        summed = total(replies)
        nominal = [dot(w,[dot(row,summed) for row in g]) for w in basis]
        log = dict(width=d,prior=count,visible=len(evidence.rows),paid=0)
        steps.append(log)

        def ask(t):
            log['paid'] += 1
            return read(combine(t,basis))

        local = axes(d)
        if mode=='cold':
            field = [ask(t) for t in local]
            log['route'] = 'measure'
        elif mode=='trust':
            field = nominal
            log['route'] = 'trust'
        elif count==r:
            # All possible discrepancies are now combinations of witnessed
            # directions. Buy only a separating set of scalar coordinates.
            delta = [0]*d
            for j,row in evidence.rows.items():
                weight = Q(ask(local[j])-nominal[j]-delta[j],row[j])
                delta = [x+weight*a for x,a in zip(delta,row,strict=True)]
            field = [x+y for x,y in zip(nominal,delta,strict=True)]
            log['route'] = 'span'
        else:
            trial = Space()
            if mode!='calibrate' and any(nominal):
                for t in kernel(local,[[x] for x in nominal]):
                    trial.add(t+[-ask(t)])
            if trial.rows and all(row[-1]==0 for row in trial.rows.values()):
                # We can act without identifying the scale.
                field = nominal
                log['route'] = 'cleared'
            else:
                for t in local:
                    if any(trial.reduce(t+[0])[:-1]):
                        trial.add(t+[-ask(t)])
                field = [trial.reduce(t+[0])[-1] for t in local]
                log['route'] = 'resolve'
                if mode!='erase':
                    evidence.add(primitive([x-y for x,y in zip(field,nominal,strict=True)]))
                    if len(evidence.rows)>log['visible']:
                        count += 1
        if not any(field):
            return dict(status='refused',steps=steps)
        basis,evidence = project(basis,evidence,field)
        log.update(rank=count,field=primitive(field))
        if mode=='live':
            mem = carry(dict(basis=basis,witnesses=list(evidence.rows.values()),rank=count))
            basis,evidence,count = mem['basis'],Space(mem['witnesses']),mem['rank']
    return dict(status='solved',steps=steps,model=solve(commands,replies))
