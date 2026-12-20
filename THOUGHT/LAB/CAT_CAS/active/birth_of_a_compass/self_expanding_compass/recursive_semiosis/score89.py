"""No meta-updates on target streams.

FRAME: bridge
CONSTRUCTION INPUTS: public predictions and previous observations
VERIFICATION INPUTS: future labels and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B score89.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer a learner's own trust revision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim
"""
import json
import sys
from hashlib import sha256
import numpy as np
from inward89 import HERE,GATE,START,BAYES,DISCOUNT,batch,bayes,discount,predict,save

POLICY = '8dc2fe4db460565ad4ce20177ffde33bdde7e53e1c241511481955ccd4eabd5b'


def panel(policy,base):
    x,y,cost = batch(base,128,plane=base!=891000,stable=base==893000)
    b = np.array(policy['real']['final'])
    preds = dict(final=predict(x,y,b),blocked=predict(x,y,START),
                 first=predict(x,y,np.array(policy['real']['first'])),
                 sham=predict(x,y,np.array(policy['sham']['final'])),
                 discount=discount(x,y,*DISCOUNT[np.argmin(policy['discount'])]),
                 share=bayes(x,y,[BAYES[np.argmin(policy['bayes'])]]),
                 mixture=bayes(x,y,BAYES))
    noise = float(np.abs(preds['final']-predict(x[:,:,::-1],y,b)).max())
    errors = {k:((f-y)**2).mean(0).tolist() for k,f in preds.items()}
    hits = {k:int(((f>=.5)==y).sum()) for k,f in preds.items()}
    means = {k:float(np.mean(z)) for k,z in errors.items()}
    rival = min((k for k in means if k!='final'),key=means.get)
    print(base, rival, means, hits, noise)
    return dict(errors=errors,means=means,hits=hits,noise=noise,rival=rival,setup=cost)


def record(p,k,n):
    passes = dict(final=1152,blocked=0,first=1152,sham=1152,
                  discount=6912,share=6912,mixture=0)[k]
    return dict(value=p['means'][k],costs={'source observations':73728 if passes else 0,
                'source stream passes':passes,'target observations':12288,'experts':n})


def score():
    raw = (HERE/'policy89.json').read_bytes()
    assert sha256(raw).hexdigest()==POLICY
    policy = json.loads(raw)
    panels = {name:panel(policy,seed) for name,seed in
              [('lamps89',891000),('planes89',892000),('stable89',893000)]}
    stable = panels['stable89']['means']
    valid = (stable['final']-stable['blocked']<=.005
             and sum(z['accepted'] for z in policy['real']['log'])>=2
             and max(p['noise'] for p in panels.values())<=1e-9)
    rows = {}
    for label,n in [('lamps89',20),('planes89',32)]:
        p = panels[label]
        rows[label] = dict(candidate=record(p,'final',n),baseline=record(p,p['rival'],n),
                           noise=p['noise'],uncertainty=0,valid=valid,
                           signal=max(0.,p['means']['blocked']-p['means']['final']))
    digest = sha256((GATE/'012.plan.json').read_bytes()).hexdigest()
    save(HERE/'scores89.json',panels)
    save(HERE/'pairs89.json',dict(plan_sha256=digest,trials=['recurrent-edit89'],rows=rows))


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('record or check with assertions')
    score()
