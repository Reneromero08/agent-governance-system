"""Descriptive audit after scoring. No refitting or new interventions.

FRAME: readout
OFF-FRAME: prediction on real archived precision interventions, no installed changes
CARRIER: software_orbit
REPRO: bash register.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed experimental software models and inputs
REPRO: python -B register_attribution.py
"""
import base64
from collections import Counter
import json
import zlib
import numpy as np
from register_expand import read,bits


def audit():
    archive = read('recast_records')
    cases = [c for panel in archive['panels'].values() for c in panel['cases']]
    samples = {}
    total = Counter()
    details = {}
    for c,t,result,f,a in zip(cases,read('section_calibration')['cases'],read('register_programs'),
                              read('register_forecasts')['cases'],read('register_answers')['cases'],strict=True):
        assert c['seed']==t['seed']==f['seed']==a['seed']
        model = result['fit']['model']
        rule = model['programs'][f['recipe']]
        typ,shape,raw = rule['weights']
        w = np.frombuffer(zlib.decompress(base64.b64decode(raw)),dtype=typ).reshape(shape)
        x = bits(f['actions'],t['inputs'])
        d = x.shape[1]
        assert model['terms'][:d]==[[j] for j in range(d)]
        z = x @ w[:d] @ rule['emit']+rule['b']
        original = np.tile(model['base'],(len(x),1))
        original[:,model['idx']] = z>0
        truncated = (original @ (1<<np.array(t['outputs']))).tolist()
        p = f['predictions']
        state = Counter()
        for i,(actual,full,partial,old,solo) in enumerate(zip(a['labels'],p['candidate'],
                   truncated,p['old'],p['private'],strict=True)):
            if full!=partial:
                state['changed'] += 1
                state['helped' if full==actual else 'hurt' if partial==actual else 'neither'] += 1
            if i>=256 and actual:
                for tag,test in [('rescued',full==actual and old==solo==0),
                                 ('missed',full==0 and old==actual)]:
                    if tag not in samples and test:
                        samples[tag] = dict(sender=c['seed'],action=i,truth=actual,
                            candidate=full,old=old,private=solo,deleted=p['delete'][i],
                            parents=[int(v,16).bit_count() for v in f['parents'][i-256]],
                            entries=int(f['actions'][i],16).bit_count())
        details[str(c['seed'])] = dict(state)
        total.update(state)
    assert total['changed']==sum(r['product_changed'] for r in read('register_expansion').values())
    return dict(changes=dict(total),per_model=details,examples=samples)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2,sort_keys=True))
