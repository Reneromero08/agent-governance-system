"""Read-only replication of two pinned notes. No model, network or server."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import runpy
import sys
import numpy as np
from scipy.stats import linregress

LAB = Path(__file__).resolve().parents[2]
BASE = LAB / 'FORMULA/baselines'
ROOT = LAB / 'FORMULA/data/v4/qec_precision_sweep'


def paths():
    core = runpy.run_path(str(BASE/'v1/questions/high_q38_1520/tests/noether.py'))
    for n in (101, 201, 401):
        t = np.linspace(0., 1., n)
        dt = 1/(n-1)
        phi = np.sqrt(2)*t
        great = np.column_stack([np.cos(t), np.sin(t), np.zeros(n)])
        small = np.column_stack([.5*(1+np.cos(phi)), np.sin(phi)/np.sqrt(2), .5*(1-np.cos(phi))])
        for name, x, expected in [('great', great, 0.), ('small', small, 1.)]:
            assert np.allclose(np.linalg.norm(x,axis=1),1)
            cv = core['angular_momentum_conservation_test'](x)['cv']
            v = core['geodesic_velocity'](x)
            L = np.stack([core['angular_momentum_tensor'](r,u) for r,u in zip(x,v)])
            change = (L[3:-1]-L[1:-3])/(2*dt)
            acc = (x[3:-1]-2*x[2:-2]+x[1:-3])/dt**2
            pos = x[2:-2]
            tangent = acc-pos*np.sum(acc*pos,axis=1,keepdims=True)
            D = np.linalg.norm(change,axis=(1,2))/np.sqrt(2)
            T = np.linalg.norm(tangent,axis=1)
            print(n,name,'CV, tensor rate, tangent',cv,D.mean(),T.mean())
            assert cv<1e-10 and max(abs(D-expected).max(),abs(T-expected).max())<2e-4


def screening():
    """Rebuild test 1 with all common orders of the held distances."""
    data = defaultdict(list)
    for name in ['v8/results/v8_depol','v9/results/20260517T214104Z']:
        raw = (ROOT/name/'sweep.json').read_bytes()
        print(name,sha256(raw).hexdigest())
        for r in json.loads(raw)['conditions']:
            data[float(r['physical_error_rate']), int(r['distance'])].append(r)
    rows = {(p,d):[float(np.mean([r[k] for r in g])) for k in ('log_suppression','syndrome_density')]
            for (p,d),g in data.items()}
    def slope(x,y):
        return float(np.linalg.lstsq(np.column_stack([x,np.ones_like(x)]),y,rcond=None)[0][0])
    sets = []
    for p in sorted({i for i,d in rows}):
        train = [d for d in (3,5,7) if (p,d) in rows]
        test = [d for d in (9,11,13,15) if (p,d) in rows]
        if len(train)<2 or len(test)<3:
            continue
        assert len(test)==4
        y = np.array([rows[p,d][0] for d in test])
        syn = float(np.mean([rows[p,d][1] for i,d in rows if i==p and d in train]))
        if syn<1e-15:
            continue
        sigma = math.exp(slope([(d-1)//2 for d in train],[rows[p,d][0] for d in train]))
        psi = .016865/syn
        x = np.arange(4,8)*math.log(max(sigma,1.e-10))+math.log(psi)
        sets.append((p,x,y,psi))
    print('groups',len(sets),'exactly flat responses',[p for p,x,y,w in sets if np.ptp(y)==0])
    def score(idx,omit_flat):
        pairs = []
        for p,x,y,w in sets:
            if omit_flat and np.ptp(y)==0:
                continue
            alpha = slope(x[list(idx)],y[list(idx)])
            if alpha>0:
                pairs.extend((d*w,1/alpha) for d in range(4,8))
        if len(pairs)<=3:
            return 'insufficient'
        f = linregress(*zip(*pairs))
        return round(float(f.rvalue**2),4),bool(f.slope>0 and f.rvalue**2>.1)
    for drop in [False,True]:
        print('omit flat',drop,Counter(score(i,drop) for i in permutations(range(4))))


def donor(neo):
    sys.path.insert(0,str(neo/'tools/qwen35-small-probe/qtape/holo/receiver'))
    import cross_score as c
    opening = c.b.read('opening')
    assert c.b.LAB.resolve()==(neo/'lab').resolve()
    keys = {k:bytes.fromhex(v) for k,v in opening['keys'].items()}
    x,order = c.b.source(keys)
    inv = np.argsort(order)
    a = c.b.read('receiver')
    assert c.sha(c.b.location('receiver').read_bytes())==opening['locks']['receiver']
    preds = [np.array(a['predictions'][k])[inv] for k in ('linear','residual')]
    def norm(u):return np.linalg.norm(u,axis=-1)
    def measures(v):
        u,t = v[:,:8],x[:,:8]
        cos = (u*t).sum(1)/(norm(u)*norm(t))
        radial = (norm(u)-norm(t))**2/8
        angular = 2*norm(u)*norm(t)*(1-cos)/8
        mse = ((u-t)**2).mean(1)
        assert np.allclose(radial+angular,mse,atol=1e-14,rtol=0)
        angles = np.degrees(np.arccos(cos))
        print('MSE, radial, weighted angle, cosine, degrees',*(v.mean() for v in (mse,radial,angular,cos,angles)))
        return angles
    linear,residual = map(measures,preds)
    u,v = (r[:,:8] for r in preds)
    def swap(a,b):
        return np.mean(((norm(a)/norm(b))[:,None]*b-x[:,:8])**2)
    dd = np.array([[swap(a,b) for b in (u,v)] for a in (u,v)])
    print('MSE by norm row and direction column',dd,'mean directional cost',np.diff(dd,axis=1).mean())
    for i,k in enumerate(c.b.KEYS):
        sl = slice(i*512,(i+1)*512)
        q = c.old.questions(c.b.derive(keys)[k],k)
        rates = [c.prior.score(v[sl],q,x[sl])[0][:,:24].mean() for v in preds]
        delta = (residual-linear)[sl].reshape(64,8).mean(1)
        ids = np.random.default_rng(c.BOOT[i]).integers(64,size=(30000,64))
        print(k,'accuracy',*rates,'angular change',delta.mean(),np.quantile(delta[ids].mean(1),[.025,.975]))
        assert delta.mean()>0


if __name__=='__main__':
    paths()
    screening()
    if len(sys.argv)>1:
        donor(Path(sys.argv[1]).resolve())
