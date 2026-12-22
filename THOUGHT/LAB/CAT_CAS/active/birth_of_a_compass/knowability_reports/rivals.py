"""Use predicted model disagreements to generate physical measurements.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_rivals.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating signed countermodels from ambiguous experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import torch

from coframe import (OPS, pressure, menu, observe, compile_model, encode, new_model,
                     envelope, transition, digest, open_record, KIND)
from rival_worlds import candidates, census, wiring, commit, answer

NEURAL = ('live','rename','gap','coverage','cyclic','frozen','warm','source')


def select(arm,d,log,machine,options,total,model):
    edges = machine['edges']
    moves, rows, spans = [], [], {}
    n = len(edges)
    free = sum(3-len(r) for r in edges)
    for w,(i,m) in options.items():
        u,a = log[i]['state'],w[-1]
        if a in edges[u]:
            continue
        start = len(moves)
        for v in candidates(edges,u,a,d):
            k = OPS.index(a)
            moves.append((u,k,v))
            rows.append([[float(b==a) for b in OPS]+[float(v==u),float(v==n),
                        float(u!=v and v<n),k/3,1.],
                        [len(edges[u])/3,len(edges[v])/3 if v<n else 0.,u/d,v/d,
                         n/d,free/(3*d),len(w)/(2*d),1.],
                        [(len(log)-1)/(2*d),m/total,0.,0.,i/(2*d),
                         len(options)/(3*d),float(u==0),1.]])
        assert start < len(moves)
        spans[w] = (start,len(moves))
    counts = census(wiring(edges),tuple(moves),d) if moves else ()
    for t,(odd,defined) in zip(rows,counts,strict=True):
        t[2][2:4] = [odd/total,defined/total]
    preds = model(rows) if rows and model is not None else None
    values = preds.detach().tolist() if preds is not None else [1.]*len(moves)
    ranks, predictions = {}, {}
    for w,(i,m) in options.items():
        value = 0.
        if w in spans:
            start,stop = spans[w]
            z = sum(values[start:stop])
            beliefs = [p/z for p in values[start:stop]]
            outcomes = [v for _,_,v in moves[start:stop]]
            odds = [p*c[0] for p,c in zip(beliefs,counts[start:stop])]
            spec = max(range(len(odds)),key=odds.__getitem__)
            value = (sum(p*c[1] for p,c in zip(beliefs,counts[start:stop]))
                     if arm=='coverage' else sum(odds))
            predictions[w] = (outcomes,beliefs,spec,counts[start+spec][0])
        ranks[w] = (0 if arm=='gap' else -round(value,8),-m,w)
    w = min(ranks,key=ranks.get)
    if w not in spans:
        return w,None,None,None,len(moves)
    u = log[options[w][0]]['state']
    outcomes,beliefs,spec,odd = predictions[w]
    proposal,expected = commit(log,machine,w,u,outcomes[spec],odd,d)
    proposal.update(options=outcomes,probabilities=beliefs)
    start,stop = spans[w]
    return w,proposal,expected,preds[start:stop] if preds is not None else None,len(moves)


def acquire(arm,d,read,seed,weights=None,start=None,cut=None,save=False):
    model = new_model(weights) if arm in NEURAL else None
    log = [observe([], '', None, read, 1<<d)] if start is None else list(start)
    pins, before = [], []
    planned = hypotheses = updates = 0
    machine = compile_model(log)
    stopped,total = pressure(machine,d)
    while len(log) <= (3*d+1)//2:
        options = menu(log,machine['edges'],stopped,cut)
        if not options:
            break
        planned += len(options)
        w,proposal,expected,scores,size = select(arm,d,log,machine,options,total,model)
        hypotheses += size
        if save:
            before.append(model.export())
        i,m = options[w]
        row = observe(log,w,i,read,1<<d)
        log.append(row)
        machine = compile_model(log)
        if proposal is not None:
            v = row['state']
            labels = proposal['options']
            label = labels.index(v)
            selected = [j for j,(a,b) in enumerate(expected) if a==answer(machine,w)]
            assert len(selected)<=1
            hit = v==proposal['destination'] and len(selected)==1
            if hit:
                assert answer(machine,proposal['challenge']) == expected[selected[0]][1]
            row.update(proposal=proposal,matched=selected,
                       settled=hit and len(proposal['challenge'])==2*d+1)
            if model is not None and arm!='frozen':
                if arm=='cyclic':
                    label = (label+1)%len(labels)
                target = torch.zeros_like(scores)
                target[label] = 1.
                rms = torch.linalg.vector_norm(scores-target)/(len(labels)**.5)
                model.update(rms,0.,False)
                updates += 1
        else:
            assert cut is not None
        lost = sum(stopped.values())
        stopped,_ = pressure(machine,d)
        left = sum(stopped.values())
        row.update(mass=m,unresolved=left,gain=(lost-left)/lost if lost else 0.)
        if model is not None:
            raw,log = encode(model,log)
            pins.append(digest(raw))
            machine = compile_model(log)
    state = dict(machine=machine,history=log,weights=model.export() if model is not None else None)
    raw = envelope(KIND,state,[transition({},state,'project',0)],'signed rival predictions')
    state = open_record(raw,digest(raw),KIND)
    assert compile_model(state['history'])==state['machine']
    return state,raw,dict(checkpoints=pins,planned=planned,hypotheses=hypotheses,updates=updates),before
