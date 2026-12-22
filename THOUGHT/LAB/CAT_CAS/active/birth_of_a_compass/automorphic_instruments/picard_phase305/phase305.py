"""Study 305. Unordered moment search and exact independent audit.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar
"""
import numpy as np
from itertools import product

CAP = 40
KEYS = sorted([(a,b) for a in range(CAP+1) for b in range(-CAP,CAP+1)
               if (a or b>0) and abs(a)+abs(b)<=CAP],
              key=lambda k:(sum(map(abs,k)),k))


def blind(z):
    # No times, group, rates, permutation key, or target passed.
    u,v = z.T
    moments = (u[None,:]**np.arange(CAP+1)[:,None]) @ (
        v[:,None]**np.arange(-CAP,CAP+1)[None,:])/len(z)
    values = {k:moments[k[0],CAP+k[1]] for k in KEYS}
    locked = {k:v for k,v in values.items() if abs(v)>=1-1e-10}
    k = next(iter(locked),None)
    return locked,dict(first=k,degree=sum(map(abs,k)) if k else None,
                       value=[locked[k].real,locked[k].imag] if k else None,
                       degree4=max(abs(w) for (a,b),w in values.items() if a+abs(b)<=4),
                       single=max(abs(w) for (a,b),w in values.items() if a*b==0),
                       unlocked=max(abs(w) for j,w in values.items() if j not in locked),
                       count=len(locked))


def cloud(rates,offsets,n,shift,rng,control=None):
    t = (np.arange(n)+shift)*2*np.pi/n
    z = np.exp(1j*(t[:,None]*np.array(rates)[None,:]+np.pi/4))
    table = (z[:,None,:]*1j**np.array(offsets)[None,:,:]).reshape(-1,2)
    if control=="shuffle":
        rng.shuffle(table[:,1])
    if control=="random":
        table = np.exp(2j*np.pi*rng.random(table.shape))
    rng.shuffle(table)
    return table


def run():
    tracked = [(0,0)]
    joint = [(j,j) for j in range(4)]
    orbit = [(3*j%4,2*j%4) for j in range(4)]
    full = list(product(range(4),repeat=2))
    cases = [("tracked",(3,2),tracked),("joint",(3,2),joint),
             ("same_orbit",(3,2),orbit),("anonymous",(3,2),full),
             ("swap_reflect",(-2,3),tracked),("above_cap",(23,19),tracked)]
    for r in [(5,3),(7,4)]:
        for suffix,offsets in [("one",tracked),("all",full)]:
            cases.append((str(r)+suffix,r,offsets))
    rng = np.random.default_rng(305)
    out = {}
    for name,rates,offsets in cases+[("random",(3,2),tracked),("shuffle",(3,2),tracked)]:
        first,x = blind(cloud(rates,offsets,521,0,rng,name))
        second,y = blind(cloud(rates,offsets,601,.381,rng,name))
        expected = set()
        if name not in ("shuffle","random"):
            for a,b in KEYS:
                if a*rates[0]+b*rates[1]==0 and all((a*i+b*j)%4==0 for i,j in offsets):
                    expected.add((a,b))
        error = max((abs(first[k]-second[k]) for k in first.keys()&second.keys()),default=0.)
        out[name] = dict(train=x,test=y,error=error,samples=[521*len(offsets),601*len(offsets)],
                         passed=set(first)==set(second)==expected and bool(error<1e-9))

    bad,z = blind(cloud((7,4),tracked,17,0,rng))
    fine,_ = blind(cloud((7,4),tracked,601,.381,rng))
    key = z["first"]
    alias = dict(coarse=z,rejected=key is not None and key not in fine)
    # If the clock survives, same-frame fourth powers cancel all offsets.
    t = np.arange(521)*2*np.pi/521
    frames = (np.exp(1j*(t[:,None,None]*np.array([3,2])+np.pi/4))
              *1j**np.array(full)[None,:,:])
    s = (frames**4).mean(axis=1)
    velocity = np.angle((s[1:]*s[:-1].conj()).mean(axis=0))*521/(8*np.pi)
    tracked_z = frames[:,0,:]
    ratios = tracked_z[1:]*tracked_z[:-1].conj()
    tracked_velocity = np.angle(ratios.mean(axis=0))*521/(2*np.pi)
    return dict(cases=out,alias=alias,characters=len(KEYS),time_tracked=tracked_velocity.tolist(),
                time_grouped=velocity.tolist(),
                passed=bool(all(t["passed"] for t in out.values()) and alias["rejected"]
                            and np.allclose([velocity,tracked_velocity],[3,2],atol=1e-10,rtol=0)))
