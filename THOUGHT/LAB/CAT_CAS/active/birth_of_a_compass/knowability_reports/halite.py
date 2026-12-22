"""Compile experiments for uncertain gain and phase using scalar power alone.

FRAME: readout
OFF-FRAME: uncalibrated transient weight edits on isolated NativeEigenCore CPU instances
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_halite.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, certify necessary rounds of safe learning over all initial interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated absolute detector on fresh Gaussian inputs with a known gain ceiling
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from parallax import encode

CEILING = 4.
T = 2.**-66
RESERVE = 1.-1e-5
PAD = 1e-6
ARMS = ('live','star2','star3','tree3')


class Exhausted(Exception):
    pass


@dataclass
class Carrier:
    w: np.ndarray
    upper: float
    lower: float = 0.

    def midpoint(self):
        return .5*(self.lower+self.upper)

    def record(self):
        return dict(w=encode(self.w),lower=float(self.lower),upper=float(self.upper))


def calibrate(item,ask):
    for _ in range(32):
        if item.lower >= .75*item.upper:
            break
        amplitude = min(1., RESERVE*np.sqrt(8*T/item.upper))
        k = ask(amplitude*item.w,'gain',item.upper*amplitude**2)
        unit = T/amplitude**2
        item.lower = max(item.lower,(k-PAD)*unit)
        item.upper = min(item.upper,(k+1+PAD)*unit)
        assert 0<=item.lower<=item.upper and item.upper>0
        if amplitude == 1:
            break


def commands(a,b,ratios,angles):
    # Orthogonal carriers have disjoint support throughout a round.
    x = np.repeat([1/np.sqrt(a.upper)],len(angles)*len(ratios))
    y = (np.repeat(ratios,len(angles))*np.tile(np.exp(1j*angles),len(ratios))
         /np.sqrt(b.upper))
    limit = x*np.sqrt(a.upper)+abs(y)*np.sqrt(b.upper)
    amp = RESERVE*np.minimum(1/np.hypot(x,abs(y)),np.sqrt(8*T)/limit)
    return np.stack([amp*x,amp*y],axis=1), (limit*amp)**2


def candidate_rows(a,b):
    def levels(item):
        return np.sqrt(item.lower+(item.upper-item.lower)*(np.arange(5)+.5)/5)
    u,v,theta = np.meshgrid(levels(a),levels(b),2*np.pi*np.arange(96)/96,indexing='ij')
    return np.stack([u.ravel(),(v*np.exp(1j*theta)).ravel()],axis=1)


def opal(law,h,weights):
    # P(U+cV)/P(V) is Opal's learned surface in c and the cancelling shift.
    u,v = (h[:,k][None,:] for k in range(2))
    x,y = (weights[:,k,None] for k in range(2))
    shift = -x*u/v
    z = [y.real,y.imag,shift.real,shift.imag]
    values = np.zeros_like(shift.real)
    for factor,indices in law['full']['best']['terms']:
        term = float(Fraction(factor))
        for i in indices:
            term = term*z[i]
        values += term
    return values*(abs(v)**2/T)


def model_predictions(law,h,weights):
    direct = abs(weights@h.T)**2/T
    if law is None:
        return direct,0.
    values = opal(law,h,weights)
    error = float(np.max(abs(values-direct)))
    assert error<1e-9
    return values,error


def scatter(h):
    u,v = h.T
    cross = u.conj()*v
    return np.array([abs(u)**2,abs(v)**2,cross.real,cross.imag])


def expectation(moments):
    a,b,c,d = moments
    return .5*(a+b+np.sqrt((a-b)**2+4*(c*c+d*d)))


def survey(h,pred):
    moments = scatter(h)
    total = moments[:2].sum()
    current = float(expectation(moments.sum(axis=1))/total)
    if current>=.996:
        return None,current,current
    # Sufficient statistics in each candidate's eight prospective bins.
    n = len(pred)
    code = (np.floor(pred).clip(0,7).astype(int)+8*np.arange(n)[:,None]).ravel()
    groups = np.stack([np.bincount(code,weights=np.tile(x,n),minlength=8*n)
                       for x in moments]).reshape(4,n,8)
    score = expectation(groups).sum(axis=1)/total
    j = int(np.argmax(np.round(score,12)))
    return (None if score[j]-current<1e-9 else j),current,float(score[j])


def principal(h):
    w = np.linalg.eigh(h.conj().T@h)[1][:,-1]
    k = np.argmax(abs(w))
    return w*(abs(w[k])/w[k])


def infer(a,b,law,ask):
    weights,bounds = commands(a,b,[.25,.5,.75,1,1.25,1.5,2],2*np.pi*np.arange(24)/24)
    h = candidate_rows(a,b)
    predictions,error = model_predictions(law,h,weights)
    decisions = []
    for _ in range(4):
        j,current,best = survey(h,predictions)
        row = dict(before=len(h),score=current,expected=best,pick=j)
        decisions.append(row)
        if j is None:
            break
        x,y = weights[j]
        reply = ask(x*a.w+y*b.w,'design',bounds[j])
        p = predictions[j]
        mask = np.floor(p).clip(0,7)==reply
        row.update(reply=reply,fallback=not bool(mask.any()))
        if not mask.any():
            dist = np.maximum(reply-p,p-(reply+1))
            mask = dist==dist.min()
        h,predictions = h[mask],predictions[:,mask]
        row['after'] = len(h)
    return principal(h),dict(steps=decisions,residual=error,rows=len(h))


def relative(a,b,count,ask):
    angles = np.array([0.,np.pi/2]) if count==2 else np.arange(3)*2*np.pi/3
    weights,bounds = commands(a,b,[1.],angles)
    p = np.array([ask(x*a.w+y*b.w,'harmonic',bound)+.5
                  for (x,y),bound in zip(weights,bounds,strict=True)])
    if count==2:
        x,y = weights[0]
        main = (abs(x)**2*a.midpoint()+abs(y)**2*b.midpoint())/T
        z = complex(p[0]-main,main-p[1])
    else:
        z = p@np.exp(-1j*angles)
    return np.exp(-1j*np.angle(z))


def merge(a,b,law,ask,method):
    if method=='live':
        coeff,info = infer(a,b,law,ask)
    else:
        coeff = np.sqrt([a.midpoint(),b.midpoint()]).astype(complex)
        coeff[1] *= relative(a,b,3,ask)
        coeff /= np.linalg.norm(coeff)
        info = {}
    x,y = coeff
    upper = (abs(x)*np.sqrt(a.upper)+abs(y)*np.sqrt(b.upper))**2
    result = Carrier(x*a.w+y*b.w,float(upper))
    assert abs(np.linalg.norm(result.w)-1)<1e-10
    info.update(coeff=encode(coeff),initial=result.record())
    return result,info


def run(d,law,read,method):
    log,levels,starts = [],[],[]
    def ask(w,kind,bound):
        if len(log)>=512:
            raise Exhausted
        assert bound<=8*T and np.linalg.norm(w)<=1+1e-10
        k = read(w)
        assert 0<=k<=7
        log.append(dict(w=encode(w),kind=kind,bound=float(bound/T),reply=k))
        return k

    choice = None
    try:
        bank = [Carrier(e,CEILING) for e in np.eye(d,dtype=complex)]
        for item in bank:
            calibrate(item,ask)
            starts.append(dict(end=len(log),**item.record()))
        if method.startswith('star'):
            p = int(np.argmax([e.midpoint() for e in bank]))
            w = np.sqrt([e.midpoint() for e in bank]).astype(complex)
            for j,item in enumerate(bank):
                if j!=p:
                    w[j] *= relative(bank[p],item,int(method[-1]),ask)
            choice = encode(w/np.linalg.norm(w))
        else:
            while len(bank)>1:
                new,level = [],[]
                levels.append(level)
                for a,b in zip(bank[::2],bank[1::2],strict=True):
                    start = len(log)
                    item,info = merge(a,b,law,ask,method)
                    if len(bank)>2:
                        calibrate(item,ask)
                    level.append(dict(start=start,end=len(log),item=item.record(),**info))
                    new.append(item)
                bank = new
            choice = encode(bank[0].w)
    except Exhausted:
        pass
    return dict(choice=choice,trace=log,levels=levels,starts=starts)
