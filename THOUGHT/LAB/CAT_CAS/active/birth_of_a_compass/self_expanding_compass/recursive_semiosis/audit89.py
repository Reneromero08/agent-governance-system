"""Independent scalar updates on shared public streams.

FRAME: bridge
CONSTRUCTION INPUTS: public predictions and previous observations
VERIFICATION INPUTS: future labels and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B audit89.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer a learner's own trust revision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim
"""
import json
from math import exp, log, tanh
from pathlib import Path
from inward89 import stream, predict, bayes, np

if not __debug__:
    raise SystemExit('Requires assertions')
here = Path(__file__).resolve().parent
policy = json.loads((here/'policy89.json').read_text())
scores = json.loads((here/'scores89.json').read_text())
assert policy['bayes'].index(min(policy['bayes'])) == 4
for key in ['real','sham']:
    accepted = [z['trial'] for z in policy[key]['log'] if z['after'] < z['before']]
    assert accepted[0] == policy[key]['first'] and accepted[-1] == policy[key]['final']


def replay(x,y,weights,reference):
    n = len(x[0])
    s = [0.]*n
    ties = total = hits = violations = floor = gap = 0
    prior = [1./n]*n
    for row, label, ref in zip(x,y,reference,strict=True):
        if weights is None:
            pred = .1+.8*sum(p for p,v in zip(prior,row) if v)
            post = [p*(.9 if v == label else .1) for p,v in zip(prior,row)]
            prior = [.04/n+.96*p/sum(post) for p in post]
        else:
            a,b,c,d,e,f,g = weights
            gap = max(gap,max(s)-min(s))
            mass = [exp(z) for z in s]
            pred = sum(p for p,v in zip(mass,row) if v)/sum(mass)
            u = (2*pred-1)*(1 if label else -1)
            for j,v in enumerate(row):
                t = tanh(s[j]/3)
                m = 1 if v == label else -1
                s[j] += m*(a+d*u)+t*(b+e*u+m*(c+f*u)+g*t)
            avg = sum(s)/n
            s = [z-avg for z in s]
        assert abs(pred-ref)<1e-11
        assert (pred>=.5)==(ref>=.5) or abs(pred-.5)<1e-12
        total += (pred-label)**2
        hits += (pred>=.5)==label
        ties += abs(pred-.5)<1e-12
        dist = max(0.,.1-pred,pred-.9)
        violations += dist>1e-12
        floor += dist**2
    return total/len(y), hits, violations, floor, gap, ties


for name,base in [('lamps89',891000),('planes89',892000),('stable89',893000)]:
    data = scores[name]
    cases = [stream(i,base!=891000,base==893000) for i in range(base,base+128)]
    for arm,w in [('final',policy['real']['final']),('blocked',[1,0,0,0,0,0,0]),
                  ('first',policy['real']['first']),('sham',policy['sham']['final']),('share',None)]:
        x0 = np.array([z[0] for z in cases],float).transpose(1,0,2)
        y0 = np.array([z[1] for z in cases],float).T
        ref = bayes(x0,y0,[(.1,.04)]) if w is None else predict(x0,y0,np.array(w))
        assert ((ref>=.5)==y0).sum()==data["hits"][arm]
        rows = [replay(x,y,w,v) for (x,y,_),v in zip(cases,ref.T,strict=True)]
        assert max(abs(r[0]-z) for r,z in zip(rows,data['errors'][arm],strict=True))<1e-11
        delta = sum(r[1] for r in rows)-data["hits"][arm]
        print(arm, "hit delta",delta,"near ties",sum(r[5] for r in rows))
        assert abs(delta)<=sum(r[5] for r in rows)
        if arm=='final':
            n = len(cases[0][0][0])
            print(name,'outside',sum(r[2] for r in rows),'expected floor',
                  sum(r[3] for r in rows)/12288,'max gap',max(r[4] for r in rows),
                  'share bound',log(1+24*n),'max change',2*sum(map(abs,w)))
