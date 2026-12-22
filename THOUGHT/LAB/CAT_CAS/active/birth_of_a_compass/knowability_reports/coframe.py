"""Build a partial signed observer and spend experiments on its unresolved predictions.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_coframe.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compiling signed observations into new experiments and predicting unseen compositions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from random import Random

from audit_reflex import digest, new_model, pack, open_record
from audit_vantage import envelope, transition
from reflex import encode
from coframe_world import OPS

KIND = 'compass.coframe.v1'
NEURAL = ('live','rename','frozen','source','warm')


def observe(log, w, parent, read, n):
    bits = read(w)
    sign = bits & 1
    key = hex(bits ^ (((1<<n)-1) if sign else 0))
    aliases = [r['state'] for r in log if r.get('mask') == key]
    node = aliases[0] if aliases else sum('mask' in r for r in log)
    row = dict(word=w, parent=parent, state=node, sign=sign)
    if not aliases:
        row['mask'] = key
    return row


def compile_model(log):
    edges, masks = [], []
    for r in log:
        v = r['state']
        if 'mask' in r:
            assert v == len(edges)
            edges.append({})
            masks.append(r['mask'])
        if r['parent'] is not None:
            parent = log[r['parent']]
            u, a = parent['state'], r['word'][-1]
            f = parent['sign'] ^ r['sign']
            for x,y in ((u,v),(v,u)):
                assert edges[x].setdefault(a,[y,f]) == [y,f]
    return dict(masks=masks, edges=edges, orientation=log[0]['sign'])


def forecast(machine, w, signed=True):
    state, sign = 0, machine['orientation']
    for a in w:
        if a not in machine['edges'][state]:
            return None
        state, flip = machine['edges'][state][a]
        if signed:
            sign ^= flip
    return [state,sign]


def pressure(machine,d):
    horizon = 2*d+1
    active, stopped = {(0,''):1}, Counter()
    for t in range(horizon):
        following = Counter()
        for (u,last), count in active.items():
            for a in OPS:
                if a == last:
                    continue
                dest = machine['edges'][u].get(a)
                if dest is None:
                    stopped[u,a] += count << (horizon-t-1)
                else:
                    following[dest[0],a] += count
        active = following
        if not active:
            break
    total = 3 << (horizon-1)
    assert sum(active.values())+sum(stopped.values()) == total
    return stopped, total


def menu(log, edges, stopped, cut):
    reps = {}
    for i,r in enumerate(log):
        if i != cut:
            reps.setdefault(r['state'],i)
    options = {}
    for u,i in reps.items():
        for a in OPS:
            edge = edges[u].get(a)
            if edge is None:
                mass = stopped[u,a]
            elif edge[0] not in reps:
                mass = sum(stopped[edge[0],b] for b in OPS)
            else:
                continue
            options[log[i]['word']+a] = (i,mass)
    return options


def tokens(log, machine, choices, d, lost, total):
    n, cap = 1<<d, (3*d+1)//2
    masks, edges = machine['masks'], machine['edges']
    peak = max(1,max(m for _,m in choices.values()))
    missing = sum(3-len(e) for e in edges)
    batch = []
    for w,(i,m) in choices.items():
        parent = log[i]
        u,a = parent['state'], w[-1]
        degree = len(edges[u])
        batch.append([[float(a==b) for b in OPS]+[OPS.index(a)/3,m/peak,m/total,1.,1.],
                      [len(parent['word'])/cap,(len(log)-1-i)/cap,degree/3,float(u==0),
                       int(masks[u],16).bit_count()/n,parent.get('gain',0.),(3-degree)/3,1.],
                      [(len(log)-1)/cap,len(edges)/d,lost/total,missing/(3*len(edges)),
                       len(w)/cap,len(choices)/(3*len(edges)),m/peak,1.]])
    return batch


def acquire(arm, d, read, seed, weights=None, start=None, cut=None, save=False):
    rng, n = Random(seed), 1<<d
    log = [observe([], '', None, read, n)] if start is None else list(start)
    model = new_model(weights) if arm in NEURAL else None
    before, pins, planned = [], [], 0
    machine = compile_model(log)
    stopped, total = pressure(machine,d)
    while len(log) <= (3*d+1)//2:
        choices = menu(log,machine['edges'],stopped,cut)
        if not choices:
            break
        planned += len(choices)
        lost = sum(stopped.values())
        if model is not None:
            scores = model(tokens(log,machine,choices,d,lost,total))
            ranks = {q: m/total*(.5+p) for (q,(_,m)),p in
                     zip(choices.items(),scores.detach().tolist(),strict=True)}
            w = min(choices,key=lambda q:(-round(ranks[q],12),q))
            score = scores[list(choices).index(w)]
            if save:
                before.append(model.export())
        elif arm == 'direct':
            w = min(choices,key=lambda q:(-round(choices[q][1]/total,12),q))
        elif arm == 'short':
            w = min(choices,key=lambda q:(len(q),q))
        elif arm == 'newest':
            w = min(choices,key=lambda q:(-choices[q][0],q))
        else:
            assert arm == 'uniform'
            w = rng.choice(sorted(choices))
        i,m = choices[w]
        row = observe(log,w,i,read,n)
        log.append(row)
        machine = compile_model(log)
        stopped, _ = pressure(machine,d)
        unresolved = sum(stopped.values())
        assert unresolved <= lost
        row.update(mass=m, unresolved=unresolved, gain=(lost-unresolved)/lost if lost else 0.)
        if model is not None:
            if arm != 'frozen':
                model.update(score,row['gain'],False)
            raw,log = encode(model,log)
            pins.append(digest(raw))
            machine = compile_model(log)
            stopped, _ = pressure(machine,d)
    state = dict(machine=machine, history=log, weights=model.export() if model is not None else None)
    raw = envelope(KIND,state,[transition({},state,'project',0)],'predict unobserved signed words')
    restored = open_record(raw,digest(raw),KIND)
    assert restored == state and compile_model(restored['history']) == restored['machine']
    return restored, raw, dict(checkpoints=pins,planned=planned), before
