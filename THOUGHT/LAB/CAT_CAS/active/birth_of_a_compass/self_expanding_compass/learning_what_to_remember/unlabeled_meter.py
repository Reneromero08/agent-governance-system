"""Provide anonymous streams, separate from the learner and the answers used for scoring.

FRAME: bridge
CONSTRUCTION INPUTS: distinct probe masks issued to a metered fixture
VERIFICATION INPUTS: the active names, device identity and disturbances stay in the fixture
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from random import Random
from meter import meter
from evidence import check


def bit(s,q,d):
    return int(bool(s&q) if d else s&q==s)


def bill(n,questions,seed,s,d,toggles):
    check(len(set(questions))==len(questions) and
          all(0<q<(1<<n)-1 for q in questions),'Unavailable queries')
    ask,finish = meter(len(questions),seed,len(questions),
                       lambda i,_:bit(s,questions[i],d)^int(i in toggles))
    log = [(q,ask(i,0)) for i,q in enumerate(questions)]
    return log,finish()


def initial():
    rng = Random(1920947)
    records = []
    for j in range(120):
        qs = rng.sample(range(1,63),24)
        active = rng.randrange(1,64)
        device = rng.randrange(2)
        fault = () if j%5==0 else (rng.randrange(24),)
        records.append(bill(6,qs,674525+j,active,device,fault))
    return records
