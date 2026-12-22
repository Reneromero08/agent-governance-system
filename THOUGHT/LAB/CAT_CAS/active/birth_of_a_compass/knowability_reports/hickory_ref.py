"""Independent pair interpolation and a direct optimizer feasibility check.

FRAME: readout
OFF-FRAME: terminal signs on controlled Eigen Buddy adapter updates with changing optimizer schedules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_hickory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, convert a failed learned instrument into measurements of an unknown transition law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: scalar software control only, no language quality or deployment claim
"""
import numpy as np


def source(prefix,cuts):
    if cuts['moving']!=1 or not all(cuts['ok']):
        # An unbounded last-pulse response can prevent a first-slot reversal.
        return dict(ok=[False]*len(prefix),pulse=[0.]*len(prefix),unavailable=True)
    x = np.array(cuts['slots'])[:,1]
    z = (x/np.array(cuts['y']))**2
    u = x*x
    ratio = (z[0]-z[1])*(u[2]-u[1])/((u[1]-u[0])*(z[1]-z[2]))
    e = (ratio-1)/(u[2]-ratio*u[0])
    a,b = [1.],[e]
    for j in range(1,prefix.shape[1]+1):
        indices = np.where(np.array(cuts['slots'])[:,0]==j)[0]
        p,r = indices[0],indices[-1]
        d = (z[p]-z[r])*(1+e*u[r])*(1+e*u[p])/(u[r]-u[p])
        a.append(z[p]+d*u[p]/(1+e*u[p]))
        b.append(d)
    denom = 1+np.cumsum(prefix**2*np.array(b[:-1]),axis=1)
    val = np.sum(prefix*np.sqrt(np.array(a[:-1])/denom),axis=1)
    gap = a[-1]-b[-1]*val**2
    ans = -val*np.sqrt(denom[:,-1]/np.where(gap>0,gap,1.))
    return dict(ok=(gap>0).tolist(),pulse=np.where(gap>0,ans,0.).tolist())


def truth(h,g):
    # Iterate the physical optimizer in units of the feature gradient.
    def factor(r):
        return 1. if r==1. else 1-r
    v = h['ret'][1]*factor(h['ret'][0])*h['s']**2
    t = np.zeros(len(g))
    for i,col in enumerate(g.T):
        r = h['ret'][i+2]
        v = r*v+factor(r)*col**2
        t += h['rates'][i]*col/np.sqrt(v)
    return t,v


def grade(o,sensor):
    h = o['setup']
    prefix = np.array(o['prefix'])
    value,accum = truth(h,prefix)
    last = h['ret'][-1]
    alpha = 1 if last==1 else 1-last
    gap = h['rates'][-1]**2-alpha*value**2
    can = gap>0
    perfect = -value*np.sqrt(last*accum/np.where(can,gap,1.))
    perfect = np.where(can,perfect,0.)
    arms = dict(o['arms'])
    arms['oracle'] = dict(ok=can.tolist(),pulse=perfect.tolist())
    summary = {}
    for name,arm in arms.items():
        g = np.column_stack([prefix,arm['pulse']])
        sensor.read(g)
        w = np.array(sensor.log[-1]['weight'])
        actual,_ = truth(h,g)
        assert max(abs(w+.001*actual))<1e-10
        error = abs(w)
        yes = np.array(arm['ok'])
        exact = (can==yes)&(~yes|(error<=1e-8))
        summary[name] = [int(exact.sum()),int((can!=yes).sum()),
                         float(max(error[can&yes],default=0.))]
    return dict(seed=o['seed'],n=len(h['rates']),bounded=int(can.sum()),
                missing=o['cuts']['ok'].count(False),arms=summary)
