"""Keep the paid transcript fixed across the old, learned and independently coded readers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from random import Random
from sys import argv,path
from evidence import check,source,seal,ident,digest
from reliable_cold import current,NEW,FIT
from score_sensors import FOREIGN,PIN
from sensor_program import cost,indices,mask,act,traced
from bundle_machine import wiring,terminal
from closure_rules import decide
from error_language import interpret
from model_check import literal,expand
from sensor_control import explain
from unlabeled_meter import bit,bill


def control(n,log):
    # Independent hit-clause reconstruction for zero or one corruption.
    proposals = set()
    feasible = {}
    for j in range(-1,len(log)):
        y = {q:z^int(i==j) for i,(q,z) in enumerate(log)}
        unique,families = explain(n,y)
        if families:
            feasible[0 if j<0 else 1<<j] = {1-r:a for r,a,_ in families}
            proposals.add(unique)
    return next(iter(proposals)) if len(proposals)==1 else None,feasible


def audit(reader,n,log):
    check(len(dict(log))==len(log),'Repeated question')
    old = decide(reader,n,log)[0]
    out,branches,work = interpret(reader,n,log)
    only,worlds = control(n,log)
    copy = {m:{d:b[0] for d,b in enumerate(pair) if b} for m,_,pair in branches}
    check(only==out and copy==worlds,'Incorrect membership or action')
    if n<=11:
        complete = literal(n,log,lambda f:len(f)<=1)
        check(expand(n,log,branches)==complete,'Changed family')
    return old,out,branches,work


def fixed(n,rng):
    full = (1<<n)-1
    qs = [q for i in range(n) for q in (1<<i,full^(1<<i))]
    while len(qs)<3*n:
        q = rng.randrange(1,full)
        if q not in qs:
            qs.append(q)
    rng.shuffle(qs)
    return qs


def score(rows,key,reader,n,log,truth,d,faults,receipt):
    old,out,branches,work = audit(reader,n,log)
    actual = [i for i,(q,z) in enumerate(log) if bit(truth,q,d)!=z]
    if len(faults)<=1:
        check(actual==list(faults) and any(m==mask(actual) and parts[d]
              for m,_,parts in branches) and out in (None,truth),'Dropped true world')
    vals = (1,old==truth,old is not None and old!=truth,out==truth,
            out is not None and out!=truth,out is None,not branches,
            len(log),work,n<=11,old!=truth and out==truth)
    row = rows.setdefault(key,[0]*len(vals))
    rows[key] = [a+b for a,b in zip(row,vals,strict=True)]
    return (n,d,truth,faults,log,old,out,branches,ident(receipt))


def synthetic(reader,rows):
    rng = Random(47152901)
    for n in (7,9,11,17,31,65):
        for j in range(20):
            s = mask(rng.sample(range(n),(1,2,2,3,n//2)[j%5]))
            d = (j//5)%2
            qs = fixed(n,rng)
            flips = rng.sample(range(len(qs)),2)
            for k in range(3):
                faults = sorted(flips[:k])
                log,receipt = bill(n,qs,285301+1000*n+10*j+k,s,d,faults)
                yield score(rows,'fixed_'+str(k),reader,n,log,s,d,faults,receipt)


def panels(reader,rows):
    src = FOREIGN/'compass_reader16_cold_handoff.py'
    check(digest(src.read_bytes())==PIN,'Different external equipment')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    check(str(src)==owner.__file__,'Different external module')
    wire = wiring(reader[:14])
    families = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')
    for n in (7,11,19,43,83):
        for j in range(12):
            seed = 9801050+100*n+j
            rng = Random(seed)
            k = (1,2,2,3,4,1)[j%6]
            s = sorted(rng.sample(range(n),k))
            d = j//6
            device = ('independent_causal','twin_coupled')[d]
            rig = owner.IndependentSwitchBank(n,s,families[j%3],seed,mode=device)
            for policy in ('inherited','fixed'):
                qs = fixed(n,rng) if policy=='fixed' else []
                cap = len(qs) or cost(n)
                for toggles in ([],[0],[0,1]):
                    # This channel inverts selected responses AFTER reading the raw panel.
                    send,finish = terminal(rig,wire,cap,seed)
                    raw = []
                    def get(q):
                        z = send(set(indices(q)),reader[14][:2])
                        raw.append(z)
                        return z^int(len(raw)-1 in toggles)
                    ask,history = traced(n,get,cap)
                    if qs:
                        for q in qs:
                            ask(q)
                    else:
                        act(n,reader[20],ask)
                    receipt = finish()
                    truth = mask(rig.true_intervene())
                    check(len(raw)==len(history)==receipt['tape']['issued'] and
                          truth==mask(s) and raw==[bit(truth,q,d) for q in history],
                          'Panel law or corrupted ledger')
                    yield score(rows,'panel_'+policy+'_'+str(len(toggles)),reader,n,
                                list(history.items()),truth,d,toggles,receipt)


def main(mode):
    _,reader = current()
    rows = {}
    samples = list(synthetic(reader,rows))
    external = list(panels(reader,rows))
    for key,values in sorted(rows.items()):
        print(key,values,flush=True)
    seal('reliability_score.holo',mode,dict(reader=NEW,trial=FIT,source_panel=PIN,
         inputs=source('score_reliability.py','sensor_control.py','model_check.py',
             'error_language.py','unlabeled_meter.py','meter.py','closure_rules.py',
             'sensor_program.py','bundle_machine.py','score_sensors.py'),
         rows=rows,samples=samples,panels=external))


if __name__=='__main__':
    main(argv[1])
