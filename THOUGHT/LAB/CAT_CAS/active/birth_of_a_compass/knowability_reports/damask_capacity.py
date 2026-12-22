"""Post hoc capacity proof and independent score review on the locked observations.

FRAME: readout
OFF-FRAME: one-pass observation of the Repair Geometry sensor
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B damask_capacity.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve downstream decisions by revising the measurement itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with the published simulated sensor
"""
from collections import Counter
from fractions import Fraction
from statistics import stdev
import json

from audit_damask import ROOT,np,freeze,learner,score,open_record,PLAN,PIN,digest
from damask import read
from verify_damask import replay,cells

PROGRAMS = '6fabe63138b73822c5ee16bd6d6b0513f6bf3c0579ba6d99fc5bef086f852856'
FORECASTS = 'e5938537018b4c74366ea781eb67f904cd72a01ad4b63812f7c29b0898af10aa'


def joint(*cols):
    return len(set(zip(*cols,strict=True)))


def capacity(model,plan):
    stages = [replay(read(plan['seed']))]
    stages.extend(replay(read(r['code'])) for r in plan['learned'] if r['changes'])
    responses = [cells(model.a,s[-1])[1] for s in stages]
    old,new = responses[0],responses[-1]
    assert len(set(old))==len(set(new))==16
    # Keep every prior state at the same cut and all unread bits. Can the new
    # terminal response be reconstructed even with this extravagant privilege?
    past = []
    for j,v in enumerate(responses[1:],1):
        possible = False
        for cut in range(5,11):
            suffix = np.arange(2048)>>cut
            prefix = np.arange(2048)%(1<<cut)
            obs = [suffix]+[s[cut][prefix] for s in stages[:j]]
            if joint(*obs,v)>joint(*obs):
                possible = True
                break
        past.append(possible)
    width = joint(old,new)
    assert width>16
    return width,joint(*responses),past


def review():
    assert digest(PLAN.read_bytes())==PIN
    programs = open_record((ROOT/'damask_programs.holo').read_bytes(),PROGRAMS,'compass.damask_programs.v1')
    forecasts = open_record((ROOT/'damask.holo').read_bytes(),FORECASTS,'compass.damask.v1')
    assert programs['plan']==PIN and forecasts['programs']==PROGRAMS
    ledger = json.loads((ROOT/'damask_ledger.json').read_bytes())
    pairs = json.loads((ROOT/'damask_pairs.json').read_bytes())
    assert pairs['plan_sha256']==PIN
    widths,stacks,checks = [],[],[]
    for i,key in enumerate(['damask-local','damask-balanced']):
        risks = {m:[] for m in ('live','first','ward','plain','last','full')}
        for t in range(32):
            j = 32*i+t
            panel = 5900000+j
            chart = programs['charts'][j]
            case = ledger[key][t]
            assert panel==chart['panel']==case['panel']
            prior,_ = freeze.lower(*freeze.private(panel),seed=panel+1)
            model = learner.Instrument(prior)
            width,stack,test = capacity(model,chart['plan'])
            widths.append(width)
            stacks.append(stack)
            checks.append(test)
            kind = key.split('-')[-1]
            session, = [s for s in forecasts['sessions'][j] if score.secret(panel,s['slot'])[0]==kind]
            truth = score.secret(panel,session['slot'])[1]*2048
            coords = score.physical_coordinates(panel,model.family,model.basis)
            # Direct per-intervention changes in the recovered basis, bypassing
            # the physical Gram and price function.
            errors = np.array([truth]+[truth-coords@session['pred'][m] for m in risks])
            table = score.image_table(11,model.family)
            delta = np.concatenate([score.response(table[u],model.basis)[2] for u in score.HELD])
            money = np.square((errors@coords)@delta.T).sum(1)
            assert case['scores'][kind]['center']==money[0]
            for m,x in zip(risks,money[1:],strict=True):
                assert case['scores'][kind]['loss'][m]==x
                risks[m].append(Fraction(1000000*int(x),int(money[0])))
        values = {m:round(sum(v)/32) for m,v in risks.items()}
        best = min(('first','ward','plain','last'),key=values.get)
        row = pairs['rows'][key]
        assert [values[m] for m in ('live',best)]==[row[a]['value'] for a in ('candidate','baseline')]
        diff = [b-a for a,b in zip(risks['live'],risks[best])]
        print(key,values,best,'wins',sum(x>0 for x in diff),'2SE',2*stdev(diff)/32**.5,flush=True)
    print('joint old/new',min(widths),max(widths),'all',min(stacks),max(stacks))
    print('all prior state tests',sum(map(sum,checks)),sum(map(len,checks)),
          'prefix lengths',Counter(v.index(False) if False in v else len(v) for v in checks))


if __name__=='__main__':
    review()
