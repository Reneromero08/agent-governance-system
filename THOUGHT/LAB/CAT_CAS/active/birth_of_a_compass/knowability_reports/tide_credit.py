"""Retrospective timing, independent countermodels and the measurement price of attribution.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B tide_credit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from pathlib import Path
import json
from time import process_time
from audit_vantage import open_record
from briar import update
from briar_check import direct
from tide import step
from tide_check import plant,transition


def replay(page,read):
    log = []
    for s,z,*_ in page['wait']['jobs']:
        value,_ = direct((1<<(2*page['d']+1))-1,log,s,read)
        assert value==z
    return log


def challenge(code,n,log,jobs):
    """Only the installed rules, own responses and requested forecasts enter."""
    u = (1<<n)-1
    measured = dict(log)
    alternatives = []
    for role in ('low','high'):
        def simulate(x):
            return measured[x] if x in measured else update(u,log,x,code[role])
        shadow = []
        for s,z,*_ in jobs:
            value,_ = direct(u,shadow,s,simulate)
            assert value==z
        alternatives.append(shadow)
    costs = [len(seq) for seq in alternatives]
    signs = {(c>len(log))-(c<len(log)) for c in costs}
    if len(signs)>1:
        for (x,a),(y,b) in zip(*alternatives):
            assert x==y
            if a!=b:
                assert x not in measured and step(u,log,x)==(a,b)
                return costs,'ambiguous',x
        raise AssertionError('no distinguishing experiment')
    return costs,'inconclusive',None


def clock(g,v,w):
    a = [g]
    for x,y in zip(v,w):
        a.append(a[-1]|x|y)
    return a,[z|x for z,x in zip(a,v)]+[a[-1]]


def price(page):
    d = page['d']
    g,v,w = page['tracks']
    a,b = clock(g,v,w)
    u = a[-1]
    log = page['direct']['log']
    old = dict(log)
    ordinary = page['wait']['log']
    assert [x for x,y in ordinary[d-1:2*d-1]]==a[:-1]
    assert [x for x,y in log[d-1:]]==[g]+b[:-1]
    assert len(log)==2*d and len(ordinary)==3*d-2
    if 'delayed' in page:
        assert page['delayed']['cost']==len(ordinary)
    assert all(step(u,log,v[i])[1]==v[i] for i in range(d-1))
    # An alternative for each compulsory extra observation. On A_i
    # and subsets remove w_(i+1) from the output. In the recorded plant
    # this is exactly the set of queries below A_i containing g and w_i.
    # Use the measured synchronous and staggered paths for evaluation.
    known = old|dict(ordinary)
    for i in range(1,d):
        def different(x):
            return not x&~a[i] and x&(g|w[i-1])==(g|w[i-1])
        assert not any(different(q) for q in old)
        assert [x for x in a[:-1] if different(x)]==[a[i]]
        def alternate(x):
            return known[x]&~w[i] if different(x) else known[x]
        if d<=5:
            for x in range(u+1):
                y = transition(page['rules'],x)
                assert different(x)==(not x&~a[i] and bool(y&w[i]))
        assert alternate(a[i])==b[i]
        # A counterfactual controller can also request a skipped singleton.
        for j in range(d-1):
            known[v[j]] = v[j]
        paid = len(replay(page,alternate))
        assert paid-len(log)==i-1
    augmented = log+[[a[i],a[i+1]] for i in range(1,d-1)]
    assert len(augmented)-len(log)==d-2
    assert step(u,augmented,a[-2])==(b[-2],u)
    for j in range(2):
        assert len(replay(page,lambda x:step(u,augmented,x)[j]))==len(ordinary)
    return d,len(log),len(ordinary),len(augmented)-len(log)


def main():
    data = json.loads(Path(__file__).with_name('tide_stream.json').read_bytes())
    sites = data['sites']
    code = open_record(Path(__file__).with_name('briar.holo').read_bytes(),
                       data['base'],'compass.briar.v1')['controller']
    cpu = 0
    for page in sites:
        d,mode = page['d'],page['mode']
        if mode in ('busy','coupled'):
            g,v,w = page['tracks']
            for arm in ('wait','live'):
                for q,y in page[arm]['log']:
                    assert all(transition(plant(g,v,w,c),q)==y for c in (False,True))
            if page['epoch']==0:
                assert [p[3] for p in page['live']['candidates'][:2]]==[12,72]
        for name in ('live','direct'):
            trial = page[name]
            if trial['departure']:
                t = process_time()
                audit = challenge(code,2*d+1,trial['log'],trial['jobs'])
                cpu += process_time()-t
                print(mode,d,name,trial['cost'],'wait',page['wait']['cost'],audit)
        if mode=='busy' and 1<=page['epoch']<=5:
            print('d, early, wait, exact proof price',price(page))
    print('challenge CPU',cpu)


if __name__=='__main__':
    assert __debug__
    main()
