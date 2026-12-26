"""Expand the stored programs without importing either learner or native model.

FRAME: readout
OFF-FRAME: prediction on real archived precision interventions, no installed changes
CARRIER: software_orbit
REPRO: bash register.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed experimental software models and inputs
Run with the Lab Python and one BLAS thread: python -B register_expand.py
"""
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


def bits(actions, order):
    native = np.array([int(a,16).to_bytes((len(order)+7)//8,'little')
                       for a in actions], dtype='S'+str((len(order)+7)//8))
    raw = np.unpackbits(native.view('u1').reshape(len(native),-1),axis=1,bitorder='little')
    return (2.*raw[:,order])-1.


def verify_program(case, t, rows, saved):
    r = saved['fit']
    assert r['winner']==min(r['metrics'],key=r['metrics'].get)==rows['recipe']
    assert r['solo']==min((s for s in r['metrics'] if s.startswith('private_')),
                          key=r['metrics'].get)==rows['solo']
    train = bits(list(case['issued']['responses'])+t['fresh'], t['inputs'])[t['order']]
    unseen = bits(rows['actions'],t['inputs'])
    destinations = np.array(t['outputs'])
    report = {}
    def check(which,model,key,inputs,inspect=False):
        term = model['terms']
        assert len(set(map(tuple,term)))==len(term)
        assert all(sorted(set(w))==w and 1<=len(w)<=3 for w in term)
        p = model['programs'][key]
        kind,shape,body = p['weights']
        assert kind=='<f8'
        w = np.frombuffer(zlib.decompress(base64.b64decode(body)),dtype=kind).reshape(shape)
        emit = np.array(p['emit'])
        assert np.isin(emit,[-1,0,1]).all()
        fan = np.count_nonzero(emit,axis=1)
        assert np.all(fan>=1)
        if which=='private':
            assert np.all(fan==1)
        if which=='delete':
            w = w*(fan==1)
        # Evaluate products by parity, then expand fan-out into one polynomial per bit.
        def evaluate(x):
            v = np.empty((len(x),len(term)))
            for i,word in enumerate(term):
                v[:,i] = 1.-2.*(np.count_nonzero(x[:,word]<0,axis=1)%2)
            return v
        def pack(signs):
            reply = np.tile(model['base'],(len(signs),1))
            reply[:,model['idx']] = signs
            return (reply @ (1<<destinations)).tolist()
        features = evaluate(inputs)
        poly = w @ emit
        scores = features @ poly + p['b']
        assert pack(scores>0)==rows['predictions'][which],(case['seed'],which)
        if inspect:
            products = np.array([len(word)>1 for word in term])
            without = scores-features[:,products] @ poly[products]
            training = evaluate(train)
            all_scores = training @ poly + p['b']
            active = []
            idx = np.array(model['idx'])
            for j in np.flatnonzero(fan>1):
                reg = training @ w[:,j]
                if np.ptp(reg)==0. or np.count_nonzero(w[:,j])<2:
                    continue
                change = (all_scores-np.outer(reg,emit[j])>0)!=(all_scores>0)
                dest = np.flatnonzero(change.any(0))
                if len(dest)>=2:
                    active.append(destinations[idx[dest]].tolist())
            assert active==rows['active']
            report.update(active=active, recipe=key, terms=len(term),
                live_products=int(np.any(poly[products]!=0,axis=1).sum()),
                product_changed=int(np.any((scores>0)!=(without>0),axis=1).sum()),
                nonzero=int(np.count_nonzero(w)), variable=len(idx),
                shared=int(((fan>1)&(w!=0).any(0)).sum()),
                max_degree=max(len(word) for word,row in zip(term,poly) if row.any()),
                optimizer=dict(Counter(s[0] for s in
                      r['validation_steps']+model['steps']+r['shuffled']['steps'])))
    check('candidate',r['model'],r['winner'],unseen,True)
    check('private',r['model'],r['solo'],unseen)
    check('delete',r['model'],r['winner'],unseen)
    check('rotate',r['model'],r['winner'],np.roll(unseen,unseen.shape[1]//2,axis=1))
    check('sham',r['shuffled'],r['winner'],unseen)
    return report


def main():
    assert __debug__
    archive = read('recast_records')
    cases = [c for panel in archive['panels'].values() for c in panel['cases']]
    forecasts = read('register_forecasts')
    assert sha256((HERE/'register_programs.json').read_bytes()).hexdigest()==forecasts['programs']
    summary = {}
    for c,t,rows,saved in zip(cases,read('section_calibration')['cases'],
                              forecasts['cases'],read('register_programs'),strict=True):
        assert c['seed']==t['seed']==rows['seed']
        summary[str(c['seed'])] = verify_program(c,t,rows,saved)
    return summary


if __name__=='__main__':
    print(json.dumps(main(),sort_keys=True,indent=2))
