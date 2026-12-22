"""Infer detector scaling from old bins and compile new measurements in simulation.

FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_ochre.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark
"""
from fractions import Fraction
import numpy as np
from parallax import decode, encode

T = 2.**-48
B = 64.
PAD = 1e-6
RESERVE = 1.-1e-5
ARMS = ('live','bisect3','bisect4','bisect5','star2','star3')


def infer(archive):
    # The only data extracted from the previous run are command/answer pairs.
    histories = []
    for group in archive['families'].values():
        for model in group:
            table = {}
            for obs in model['arms']['live']['trace']:
                w = decode(obs['w'])
                nonzero = np.flatnonzero(w)
                if len(nonzero)!=1:
                    break
                j = int(nonzero[0])
                table.setdefault(j,[]).append((float(abs(w[j])),obs['reply']))
            histories.extend(table.values())
    def invert(degree,history):
        bounds = [(max(0,y-PAD)*2.**-66/x**degree,(y+1+PAD)*2.**-66/x**degree)
                  for x,y in history]
        return [max(lo for lo,_ in bounds),min(hi for _,hi in bounds)]
    trials = []
    for degree in range(1,7):
        intervals = [invert(degree,row) for row in histories]
        first = [invert(degree,row[:1]) for row in histories]
        bad = [j for j,(lo,hi) in enumerate(intervals) if lo>hi]
        trials.append(dict(degree=degree,initial_bad=sum(lo>hi for lo,hi in first),
                           failures=len(bad),witness=None if not bad else
                           dict(trace=histories[bad[0]],bounds=intervals[bad[0]])))
        if not bad:
            gains = np.mean(intervals,axis=1)
    passed = [t['degree'] for t in trials if t['failures']==0]
    evidence = dict(tests=trials,axes=len(histories),readings=sum(map(len,histories)))
    if len(passed)!=1:
        return evidence
    grid = np.quantile(gains,(np.arange(16)+.5)/16)
    evidence.update(degree=passed[0],gains=grid.tolist())
    return evidence


def curve(law,z):
    # Opal variables are real and imaginary multiplier, then cancelling shift.
    # Here the second axis contributes z and the reference contributes r.
    if law is None:
        return abs(z)**2,2*z.real,1.
    c = np.zeros((3,len(z)))
    for coeff,indices in law['full']['best']['terms']:
        if 1 in indices:
            continue
        c[indices.count(0)] += (float(Fraction(coeff))*(-z.real)**indices.count(2)
                                *(-z.imag)**indices.count(3))
    assert np.all(c[2]==1)
    return c[0],c[1],1.


def sweep(law,z,s,angle):
    # Enumerate every stable partition by moving the continuous coefficient.
    # The unshifted second term is below one unit on the training bank.
    a,b,c = curve(law,z*(s/np.sqrt(B))*np.exp(1j*angle))
    assert max(a)<1
    end = RESERVE*np.sqrt(8)-s
    order,bucket = np.nonzero((a[:,None]+b[:,None]*end+c*end**2)>np.arange(1,8))
    if not len(order):
        return None
    roots = (np.sqrt(b[order]**2+4*c*(bucket+1-a[order]))-b[order])/(2*c)
    sort = roots.argsort(kind='stable')
    left = np.r_[0.,roots[sort]]
    right = np.r_[left[1:],end]
    flux = np.zeros((len(left),8),dtype=complex)
    flux[0,0] = z.sum()
    idx = np.arange(1,len(left))
    flux[idx,bucket[sort]] = -z[order[sort]]
    flux[idx,bucket[sort]+1] = z[order[sort]]
    scores = np.round(abs(flux.cumsum(axis=0)).sum(axis=1)/abs(z).sum(),10)
    scores[right<=left] = -1.
    i = int(scores.argmax())
    r = float((left[i]+right[i])/2)
    return float(scores[i]),r,len(left)


def compile_tree(law,measurements):
    degree = measurements['degree']
    if law is not None:
        assert {len(idx) for _,idx in law['full']['best']['terms']}=={degree}
    def grow(z,depth):
        total = z.sum()
        fraction = float(abs(total)/abs(z).sum())
        node = dict(phase=float(-np.angle(total)),fraction=fraction,size=len(z),depth=depth)
        if depth==4 or fraction>=.985:
            return node
        best,attempts = None,0
        for s in [.125,.25,.5,1.,2.]:
            for angle in 2*np.pi*np.arange(32)/32:
                result = sweep(law,z,s,angle)
                if result is None:
                    continue
                score,r,count = result
                attempts += count
                if best is None or score>best[0]:
                    best = (score,r,s,float(angle))
        node['intervals'] = attempts
        if best is None or best[0]-fraction<1e-9:
            return node
        score,r,s,angle = best
        a,b,c = curve(law,z*(s/np.sqrt(B))*np.exp(1j*angle))
        bins = np.floor(a+b*r+c*r*r).clip(0,7).astype(int)
        groups = {str(key):z[bins==key] for key in np.unique(bins)}
        achieved = sum(abs(group.sum()) for group in groups.values())/abs(z).sum()
        assert abs(achieved-score)<1e-9 and len(groups)>1
        node.update(r=r,s=s,angle=angle,score=score,
                    children={k:grow(values,depth+1) for k,values in groups.items()})
        return node
    magnitudes = np.array(measurements['gains'])**(1/degree)
    z = magnitudes[:,None]*np.exp(2j*np.pi*np.arange(128)/128)
    return grow(z.ravel(),0)


def bracket(ask,j,degree,precise):
    lo,hi = 0.,B
    for _ in range(48 if precise else 32):
        if lo >= (1-2.**-16 if precise else .75)*hi:
            break
        amp = (RESERVE*(8*T/hi)**(1/degree) if lo<hi/2 or not precise
               else (2*T/(hi+lo))**(1/degree))
        x = min(amp,1.)
        k = ask({j:x},'reference' if precise else 'gain',hi*x**degree/T)
        unit = T/x**degree
        lo = max(lo,(k-PAD)*unit)
        hi = min(hi,(k+1+PAD)*unit)
        assert 0<=lo<=hi and hi>0
        if x==1:
            break
    assert not precise or lo >= (1-2.**-16)*hi
    return float(lo),float(hi)


def star(ask,d,n):
    gains = [bracket(ask,i,2,False) for i in range(d)]
    mid,upper = np.mean(gains,axis=1),np.array(gains)[:,1]
    p = int(mid.argmax())
    phase = np.ones(d,dtype=complex)
    angles = np.array([0.,np.pi/2]) if n==2 else np.arange(3)*2*np.pi/3
    for j in range(d):
        if j==p:
            continue
        x,y = 1/np.sqrt(upper[[p,j]])
        scale = RESERVE*min(np.sqrt(8*T)/2,1/np.hypot(x,y))
        x,y = x*scale,y*scale
        powers = [ask({p:x,j:y*np.exp(1j*t)},'harmonic',4*scale**2/T)+.5 for t in angles]
        if n==2:
            main = (x**2*mid[p]+y**2*mid[j])/T
            z = complex(powers[0]-main,main-powers[1])
        else:
            z = powers@np.exp(-1j*angles)
        phase[j] = np.exp(-1j*np.angle(z))
    return phase,gains


class Budget(Exception):
    pass


def run(d,program,method,read):
    log,miss = [],[]
    def ask(parts,kind,bound):
        if len(log)>=512:
            raise Budget
        w = np.zeros(d,dtype=complex)
        for k,val in parts.items():
            w[k] = val
        assert np.linalg.norm(w)<=1 and bound<=8
        reply = read(w,kind)
        log.append(dict(w=encode(w),kind=kind,bound=float(bound),reply=reply))
        return reply
    choice = gains = None
    try:
        if method.startswith('star'):
            phase,gains = star(ask,d,int(method[-1]))
        else:
            learned = method in ('live','knockout')
            degree = program['law']['degree'] if learned else 2
            lo,hi = bracket(ask,0,degree,True)
            gains = [(lo,hi)]
            phase = np.ones(d,dtype=complex)
            for j in range(1,d):
                if learned:
                    node = program['tree']
                    while 'children' in node:
                        r = 0. if method=='knockout' else node['r']
                        s = node['s']
                        x = r*(T/hi)**(1/degree)
                        y = s*(T/B)**(1/degree)*np.exp(1j*node['angle'])
                        k = ask({0:x,j:y},'mixed',(r+s)**2)
                        if str(k) not in node['children']:
                            miss.append(j)
                            break
                        node = node['children'][str(k)]
                    phase[j] = np.exp(1j*node['phase'])
                else:
                    center,radius = 0.,np.pi
                    x = np.sqrt(2*T/(hi+lo))
                    for _ in range(int(method[-1])):
                        y = .5*np.sqrt(T/B)*np.exp(-1j*(center+np.pi/2))
                        k = ask({0:x,j:y},'box',(x*np.sqrt(hi/T)+.5)**2)
                        radius /= 2
                        center += radius if k>0 else -radius
                    phase[j] = np.exp(-1j*center)
        choice = encode(phase/np.sqrt(d))
    except Budget:
        pass
    return dict(log=log,choice=choice,miss=miss,gains=gains)
