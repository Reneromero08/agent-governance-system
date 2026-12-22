"""Can a failed distinction choose the next loss mixture?

FRAME: readout
OFF-FRAME: isolated Eigen Buddy low rank phase adapters with controlled input columns
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_alder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, distinguish access from scheduling and derive the entire observable space
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic training on software copies, no model deployment or quality claim
"""
import numpy as np
from numpy.linalg import norm
from banyan import eliminate


def pair_features(x,y):
    return np.stack([np.ones_like(x),x,y,x*y],axis=-1)


def induce(old,raw):
    x,y,z = np.array([r['row'] for r in raw])
    design = pair_features(x,y)
    def fit(t):
        h = np.column_stack([design,-t[:,None]*design[:,1:]])
        ref = np.linalg.lstsq(h,t,rcond=None)[0]
        coeff = eliminate(old,h.T@h,h.T@t,False)
        return dict(rule=coeff.tolist(),error=float(norm(h@coeff-t)),
                    discrepancy=float(norm(coeff-ref)),condition=float(np.linalg.cond(h)))
    return dict(live=fit(z),mismatch=fit(np.roll(z,1)))


def compose(mode,rule,x,y):
    if mode=='add':
        return x+y
    if mode=='direct':
        return (x+y-2*x*y)/(1-x*y)
    terms = pair_features(x,y)
    return (terms@rule[:4])/(1+terms[...,1:]@rule[4:])


def project(x,q):
    for _ in range(2):
        x = x-(x@q.T)@q
    return x


def build(mode,rule,n,k,sensor):
    # No input rows or order oracle. Open-loop has the identical initial calls.
    commands,rows,events = [],[],[]
    q = np.empty((0,k))
    reason = 'complete'
    while len(q)<k:
        t = len(commands)
        if t<n:
            cmd = np.eye(n)[t]
            pred = None
            parents = []
        else:
            i,j = np.triu_indices(t)
            stack = np.array(rows)
            forecasts = compose(mode,rule,stack[i],stack[j])
            sizes = norm(project(forecasts,q),axis=1)
            winner = int(np.argmax(sizes))
            if sizes[winner]<=1e-10:
                reason = 'no predicted contrast'
                break
            a,b = int(i[winner]),int(j[winner])
            cmd = commands[a]+commands[b]
            parents = [a,b]
            pred = forecasts[winner]
        if cmd.max()>2**40:
            reason = 'copy cap'
            break
        if mode=='open' and pred is not None:
            observed = pred
        else:
            observed = np.array(sensor(cmd)['row'])
        d = project(observed,q)
        size = float(norm(d))
        error = 0. if pred is None else float(np.max(abs(observed-pred)))
        events.append(dict(parents=parents,contrast=size,error=error))
        commands.append(cmd)
        rows.append(observed)
        if error>1e-8:
            reason = 'prediction failed'
            break
        if size<=1e-10:
            reason = 'dependent reading'
            break
        q = np.vstack([q,d/size])
    return dict(reason=reason,events=events,commands=np.array(commands).tolist())
