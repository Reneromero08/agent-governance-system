"""Conditional orthogonal rotations versus a recurrence-compatible trace ensemble.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation
"""
import numpy as np


def haar_errors(rng,mu,truth,forecast,B):
    # A Haar O(2) action in the complement of the fixed visible prime vector.
    u = mu/np.linalg.norm(mu,axis=1)[:,None]
    x = np.cross(u,np.eye(3)[np.argmin(abs(u),axis=1)])
    x /= np.linalg.norm(x,axis=1)[:,None]
    y = np.cross(u,x)
    t = rng.uniform(0,2*np.pi,size=(B,len(u)))
    flip = rng.choice([-1,1],size=t.shape)
    dot = lambda a,b:np.sum(a*b,axis=-1)
    e = np.zeros(B)
    checks = []
    rotated = []
    for v,p in zip(truth,forecast,strict=True):
        a,b = dot(x,v),flip*dot(y,v)
        r = (dot(u,v)[:,None]*u+(np.cos(t)*a-np.sin(t)*b)[:,:,None]*x+
             (np.sin(t)*a+np.cos(t)*b)[:,:,None]*y)
        checks.extend([abs(dot(r,mu)-dot(v,mu)).max(),abs(dot(r,r)-dot(v,v)).max()])
        rotated.append(r)
        e += np.sum((p-r)**2,axis=(1,2))
    checks.append(abs(dot(*rotated)-dot(*truth)).max())
    return e,float(max(checks))


def compatible(rng,n,B):
    # Unit quaternions induce Haar SU(2) traces. Construct square-free products
    # using separate branch multiplication, then reconstruct from them.
    q = rng.standard_normal((B,n,3,2,4))
    t = 2*q[...,0]/np.linalg.norm(q,axis=-1)
    a,b,c = (t[:,:,j,:] for j in range(3))
    def W(x):
        return (x[...,0]-x[...,1])/(a[...,0]-a[...,1])
    u,v = W(b),W(c)
    mb,mc = b[...,::-1],c[...,::-1]
    m = np.stack([(W(a*b)-W(a*mb))/(2*u),(W(a*b)+W(a*mb))/2,
                  (W(a*c)+W(a*mc))/2],axis=2)
    d2 = (W(a*b*c)-W(a*b*mc)-W(a*mb*c)+W(a*mb*mc))/(4*u*v)
    h = d2[:,:,None]*np.stack([np.ones_like(u),u*u,v*v],axis=2)
    # Algebraic powers computed separately on each random branch.
    z2 = np.mean(t*t-1,axis=3)
    z3 = np.mean(t**3-2*t,axis=3)
    err = ((z2-(m*m+h-1))**2+(z3-(m**3+3*m*h-2*m))**2).sum(axis=(1,2))
    return err,np.mean(t*t,axis=(1,2,3))


def controls(pairs):
    rng = np.random.default_rng(295)
    B = 9999
    mu = np.array([f["primes"] for o,f in pairs])
    def pack(rows):
        return np.array(rows)[:,:6].reshape(len(mu),2,3).transpose(1,0,2)
    truth = pack([f["values"] for o,f in pairs])
    forecast = pack([o["values"] for o,f in pairs])
    real = float(((truth-forecast)**2).sum())
    errors,drift = haar_errors(rng,mu,truth,forecast,B)
    other,stat = compatible(rng,len(mu),B)
    traces = np.array([o["branches"] for o,f in pairs])
    scale = float(np.mean(traces**2))
    def lower(arr,x):
        return float((1+np.count_nonzero(arr<=x))/(B+1))
    return dict(panels=B,loss=real,rotation_min=float(errors.min()),rotation_median=float(np.median(errors)),
                rotation_lower=lower(errors,real),gram_drift=drift,
                compatible_max=float(other.max()),compatible_median=float(np.median(other)),
                compatible_pass=int(sum(other<1e-10)),trace_second=scale,
                trace_mean=float(stat.mean()),trace_025_975=np.quantile(stat,[.025,.975]).tolist(),
                trace_lower=lower(stat,scale),trace_upper=lower(-stat,-scale))
