"""Learn from earlier offers and let executable prefixes generate further questions.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_continuations.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, falsifying partition closure and reusing experimental continuations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import torch
from coframe import (OPS, pressure, observe, compile_model, encode, new_model,
                     envelope, transition, digest, pack, open_record, KIND)
from continuation_flow import offers, choose

NEURAL = ('live','rename','terminal','inverse','frozen','warm','source')


def learn(model,arm,history,x,a,y):
    rows,targets = [],[]
    for frame in history:
        for (u,b),n,tokens,*_ in frame.values():
            if b==a and u in (x,y):
                rows.append(tokens)
                targets.append(float(((x+y-u)>=n)!=(arm=='inverse')))
    assert targets
    if model is not None and arm!='frozen':
        scores = model(rows)
        rms = torch.linalg.vector_norm(scores-scores.new_tensor(targets))/(len(rows)**.5)
        model.update(rms,0.,False)
    return len(targets)


def acquire(arm,d,read,seed,weights=None,start=None,cut=None,save=False,absorb=None):
    if start is None:
        log = [observe([], '', None, read, 1<<d)]
        history = []
    else:
        log = list(start)
        weights,past = weights
        history = list(past)
        assert len(history)==len(log)-1
    model = new_model(weights) if arm in NEURAL else None
    pins,before = [],[]
    planned = hypotheses = updates = examples = 0
    machine = compile_model(log)
    stopped,_ = pressure(machine,d)
    while len(log) <= (3*d+1)//2:
        options,data,size = offers(log,machine,d,cut,absorb)
        if not options:
            break
        planned += len(options)
        hypotheses += size
        w,p = choose(model,arm,options,data)
        if save:
            before.append((model.export(),tuple(history)))
        history.append(data)
        i,m = options[w]
        u,a = log[i]['state'],OPS.index(w[-1])
        n = len(machine['edges'])
        row = observe(log,w,i,read,1<<d)
        v = row['state']
        if p is not None:
            count = learn(model,arm,history,u,a,v)
            if model is not None and arm!='frozen':
                updates += 1
                examples += count
            witness = None
            if v==n:
                mask = int(row['mask'],16)
                for prev in machine['masks']:
                    mask &= ~int(prev,16)
                assert mask
                witness = (mask & -mask).bit_length()-1
            row.update(split=p,witness=witness,offers=digest(pack(data)),examples=count)
        else:
            assert cut is not None
        log.append(row)
        machine = compile_model(log)
        lost = sum(stopped.values())
        stopped,_ = pressure(machine,d)
        left = sum(stopped.values())
        row.update(mass=m,unresolved=left,gain=(lost-left)/lost if lost else 0.)
        if model is not None:
            raw,log = encode(model,log)
            pins.append(digest(raw))
            machine = compile_model(log)
    state = dict(machine=machine,history=log,weights=model.export() if model is not None else None)
    raw = envelope(KIND,state,[transition({},state,'project',0)],'continuation through a known state')
    state = open_record(raw,digest(raw),KIND)
    assert compile_model(state['history'])==state['machine']
    return state,raw,dict(checkpoints=pins,planned=planned,hypotheses=hypotheses,
                          updates=updates,examples=examples),before
