"""Natural transfer and paired controls, locked before grading.

FRAME: bridge
CONSTRUCTION INPUTS: terminal errors on forced histories and prior natural feedback
VERIFICATION INPUTS: future labels, hidden graph and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B states90.py check && python3 -B score90.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct predictive confidence states from erased feedback
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim
"""
import json
from hashlib import sha256
import sys
import numpy as np
from states90 import BASES, HERE, GATE, natural, keys, store
from inward89 import predict

PIN = '1ee0483c380740ce19484ce00274907178e12a27f487c32fdba138320e3e3757'


def forecast(model,train,e):
    # Work in error coordinates, so public consensus bit can be fixed to zero.
    out = {'mean':np.full(e.shape,train.mean()),
           'beta':(1+e.cumsum(0)-e)/(2+np.arange(len(e))[:,None])}
    for (name,k),(other,v) in zip(keys(train),keys(e),strict=True):
        assert name==other
        size = max(k.max(),v.max())+1
        num = np.bincount(k.ravel(),weights=train.ravel(),minlength=size)
        den = np.bincount(k.ravel(),minlength=size)
        out[name] = ((num+.5)/(den+1))[v]
    for arm in ['final','immediate','shuffled']:
        m = model[arm]
        s = np.full(e.shape[1],m['start'])
        rates = np.array(m['rates'])
        nxt = np.array(m['edges'])
        values = []
        for v in e:
            values.append(rates[s])
            s = nxt[s,v]
        out[arm] = np.array(values)
    # With consensus zero the Reader 89 forecast is identically zero.
    out['reader89'] = np.zeros_like(e,float)
    return out


def panel(graphs,base):
    raw = {}
    noise = 0.
    for seed in range(base,base+24):
        model = graphs[str(seed)]
        train = natural(seed,2)
        e = natural(seed,4)
        out = forecast(model,train,e)
        changed = e.copy()
        changed[48:] = 1-changed[48:]
        alt = forecast(model,train,changed)
        noise = max(noise,max(float(abs(v[:49]-alt[k][:49]).max()) for k,v in out.items()))
        raw[str(seed)] = {k:float(np.mean((e-f)**2)) for k,f in out.items()}
    avg = {k:float(np.mean([r[k] for r in raw.values()])) for k in out}
    rival = min((k for k in avg if k!='final'),key=avg.get)
    print(base,rival,sorted(avg.items(),key=lambda z:z[1])[:5],avg['mean'],noise)
    return dict(raw=raw,avg=avg,rival=rival,noise=noise)


def score():
    data = (HERE/'graphs90.json').read_bytes()
    assert sha256(data).hexdigest()==PIN
    graphs = json.loads(data)
    theta = json.loads((HERE/'policy89.json').read_bytes())['real']['final']
    e = natural(900000,2)
    assert not predict(np.zeros((*e.shape,20)),e,np.array(theta)).any()
    panels = {k:panel(graphs,v) for k,v in BASES.items()}
    stress = panels['iid90']['avg']
    valid = (stress['final']<=stress['mean']+.001 and
             all(len(graphs[str(i)]['final']['rates'])==1 for i in range(902000,902024))
             and all(p['noise']==0 for p in panels.values()))
    rows = {}
    for name in ['cycles90','permutations90']:
        p = panels[name]
        avg = p['avg']
        n = max(len(graphs[str(i)]['final']['rates']) for i in range(BASES[name],BASES[name]+24))

        def measure(arm):
            graph = arm in ('final','immediate','shuffled')
            return dict(value=avg[arm],costs={'calibration labels':523776 if graph else 0,
                        'forced feedback steps':4195328 if graph else 0,
                        'natural source labels':0 if graph or arm in ('reader89','beta') else 6144,
                        'test labels':6144,'states in learned graph':n if arm=='final' else
                        max(len(graphs[i][arm]['rates']) for i in p['raw']) if graph else 0})

        rows[name] = dict(candidate=measure('final'),baseline=measure(p['rival']),
                          signal=max(0.,avg['mean']-avg['final']),noise=p['noise'],
                          valid=valid and n>1,uncertainty=0)
    store(HERE/'scores90.json',panels)
    store(HERE/'pairs90.json',dict(plan_sha256=sha256((GATE/'013.plan.json').read_bytes()).hexdigest(),
                                  trials=['feedback-quotient90'],rows=rows))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('record or check with assertions')
    score()
