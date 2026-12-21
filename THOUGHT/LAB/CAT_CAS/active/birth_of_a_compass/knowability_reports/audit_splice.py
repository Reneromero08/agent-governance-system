"""Sealed composition learning, receipt replay and independent ordering check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_splice.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing composition costs and generating safe order changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import perf_counter,process_time

from audit_lantern import Device
from audit_tally import replay
from lantern import calibrate
from splice import infer,order,apply
from splice_identity import inspect
from tally import Game

HERE = Path(__file__).resolve().parent
MODES = ('live','direct','short','sham')


def study(r):
    cols,bulb = r['cols'],r['lamp']
    steps = [()]+[(p,) for p in range(len(cols))]
    keys = [(q,b,w) for q in steps for b in (0,1) for w in steps]
    paid = Counter()
    def measure(handle):
        kind = 'single' if len(handle)==1 else 'composed'
        paid[kind] += 1
        assert paid['single']<=128 and paid['composed']<=64
        x,m,t = 0,0,0
        undo = ()
        fall = 1
        for i in handle:
            q,b,w = keys[i]
            for p in q:
                x = cols[p][x]
            bit = bulb[x]
            t += 1
            for p in reversed(q):
                x = cols[p][x]
            assert x==0
            m += 2*len(q)
            if bit==b:
                for p in w:
                    x = cols[p][x]
                undo = w[::-1]
                m += len(w)
                fall = 0
                break
        wrong = int(x!=0)
        for p in undo:
            x = cols[p][x]
        assert x==0
        paid['moves'] += m+len(undo)
        paid['reads'] += t
        paid['outcomes'] += 1
        assert paid['moves']<=10000
        return fall,wrong,m,t
    learned = infer(range(len(keys)),measure)
    assert learned['terms'] and learned['contradiction'] is not None
    learned.update(paid=dict(paid),keys=keys)
    learned['association'] = inspect(learned)
    return learned


def dimensions(t):
    return 0 if 'act' in t else 1+max(map(dimensions,t['children']))


def split(tree):
    sequence = []
    while 'ask' in tree:
        children = tree['children']
        stop = int(dimensions(children[0])>=dimensions(children[1]))
        sequence.append((tree['ask'],stop,children[stop]))
        tree = children[1-stop]
    return sequence,tree


def assemble(seq,tail,perm):
    t = tail
    for j in reversed(perm):
        w,b,exit_tree = seq[j]
        pair = [t,t]
        pair[b] = exit_tree
        t = dict(ask=w,children=pair)
    return t


def execute(cols,bulb,goal,start,t):
    x,m,r = start,0,0
    while t is not None and 'ask' in t:
        w = t['ask']
        for p in w:
            x = cols[p][x]
        y = bulb[x]
        for p in reversed(w):
            x = cols[p][x]
        assert x==start
        m += 2*len(w)
        r += 1
        t = t['children'][y]
    if t is None:
        return (1,0,m,r)
    for p in t['act']:
        x = cols[p][x]
        m += 1
    return (0,int(x!=goal[start]),m,r)


def profiles(seq,tail,cols,bulb,goal):
    def read(t):
        return [execute(cols,bulb,goal,x,t) for x in range(len(goal))]
    table = []
    for w,b,out in seq:
        pair = [None,None]
        pair[b] = out
        table.append(read(dict(ask=w,children=pair)))
    return table,read(tail)


def fresh(rng,k,width):
    n = k*width
    raw = [[(d-x)%n for x in range(n)] for d in range(2)]
    rng.shuffle(raw)
    labels = rng.sample(range(n),n)
    flip = rng.randrange(2)
    def rename(col):
        y = bytearray(n)
        for x,t in enumerate(col):
            y[labels[x]] = labels[t]
        return bytes(y)
    destination = rng.sample(range(k),k)
    cols = tuple(rename(col) for col in raw)
    bulb = bytes(int(labels.index(i)<width)^flip for i in range(n))
    goal = rename([destination[x//width]*width+width-1-x%width for x in range(n)])
    freq = [rng.randint(1,32) for _ in range(n)]
    return cols,bulb,goal,freq,dict(width=width,k=k,labels=labels,flip=flip,
                     order=rng.sample(range(k),k),destination=destination)


def initial(g,recipe,goal):
    k,width,labels = recipe['k'],recipe['width'],recipe['labels']
    sequence = []
    for j in recipe['order']:
        block = labels[j*width:(j+1)*width]
        w = next(word for a,word in g.actions.items() if all(a[x]==goal[x] for x in block))
        tail = dict(act=w)
        bits = sum(1<<x for x in block)
        yes = 1-recipe['flip']
        sequence.append((g.probes[bits if yes else g.full^bits],yes,tail))
    return assemble(sequence,tail,range(k-1))


def jobs(rows):
    for r in rows[3:]:
        yield tuple(map(bytes,r['cols'])),bytes(r['lamp']),bytes(r['goal']),[1]*r['n'],None,r
    rng = Random(921449)
    for k in (6,12,24,32):
        for w in (1,3):
            for _ in range(3):
                yield (*fresh(rng,k,w),None)


def oracle(seq,table,tail,demand,D):
    n = len(seq)
    time = [2*len(t[0]) for t in seq]
    blocked = [set() for _ in seq]
    limits = [n]*n
    mass = [0]*n
    base = 0
    for x,wt in enumerate(demand):
        stops = [j for j,t in enumerate(table) if not t[x][0]]
        if not stops:
            base += wt*(sum(time)+tail[x][2])
            continue
        j = stops[0]
        blocked[j].update(stops[1:])
        limits[j] = min(limits[j],D-table[j][x][3]+1)
        base += wt*table[j][x][2]
        mass[j] += wt
    lower = base
    for j in range(n):
        for k in range(j+1,n):
            u,v = time[j]*mass[k],time[k]*mass[j]
            lower += u if k in blocked[j] else min(u,v)
    def cost(perm):
        pending = sum(mass)
        total = base
        before = set()
        for slot,j in enumerate(perm,1):
            if before & blocked[j] or slot>limits[j]:
                return None
            pending -= mass[j]
            total += pending*time[j]
            before.add(j)
        return total
    out = dict(lower=lower,initial=cost(range(n)),mass=mass,
               forced=sum(map(len,blocked)),deadlines=limits)
    if n<=7:
        ok = [v for p in permutations(range(n)) if (v:=cost(p)) is not None]
        out.update(best=min(ok),legal=len(ok))
    return out,cost


def score(i,job,terms,times):
    cols,lamp,goal,freq,recipe,old = job
    now = process_time()
    dev = Device(cols,lamp)
    model,bulb = calibrate(dev)
    assert (model,bulb)==(cols,lamp) and dev.x==0
    g = Game(model,bulb,goal,len(goal))
    tree = old['live']['tree'] if old else initial(g,recipe,goal)
    seq,tail = split(tree)
    receipt = replay(cols,lamp,goal,len(goal),tree)
    if old:
        assert receipt==old['live']['bill']
    times['setup'] += process_time()-now
    now = process_time()
    D = receipt['reads']
    table,last = profiles(seq,tail,model,bulb,goal)
    observed = [p for row in table+[last] for p in row]
    times['model'] += process_time()-now
    now = process_time()
    ref,cost = oracle(seq,table,last,freq,D)
    r = dict(i=i,prior=old['i'] if old else None,n=len(goal),recipe=recipe,
             cols=list(map(list,cols)),lamp=list(lamp),goal=list(goal),demand=freq,
             paid=dict(dev.bill),acquisition=dict(g.acquisition),initial=receipt,
             sequence=seq,tail=tail,oracle=ref,profiles=len(observed),
             modeled_moves=sum(p[2] for p in observed),modeled_reads=sum(p[3] for p in observed))
    times['oracle'] += process_time()-now
    for mode in MODES:
        now = process_time()
        a,margins = order(terms,table,last,freq,D,mode)
        times[mode] += process_time()-now
        if mode=='live':
            live_margins = margins
        if mode=='direct':
            assert margins==live_margins and a['chosen']==r['live']['chosen']
        now = process_time()
        for key in ('proposal','chosen'):
            perm = a[key]
            obj = assemble(seq,tail,perm)
            bill = replay(cols,lamp,goal,len(goal),obj)
            assert bill['reads']<=D
            total = 0
            for x,weight in enumerate(freq):
                outcome = execute(cols,lamp,goal,x,obj)
                forecast = last[x]
                for j in reversed(perm):
                    forecast = apply(terms,table[j][x],forecast)
                assert outcome==forecast and outcome[:2]==(0,0)
                total += weight*outcome[2]
            assert cost(perm)==total and total>=ref['lower']
            if 'best' in ref:
                assert total>=ref['best']
            if key=='proposal':
                assert total==a['predicted']
            else:
                assert total==min(a['predicted'],ref['initial'])
                a.update(bill=bill,price=total,certified=total==ref['lower'])
        assert a['old']==ref['initial']
        r[mode] = a
        times['verify'] += process_time()-now
    return r


def main(write):
    path = HERE/'splice_stream.jsonl'
    old = path.read_text().splitlines(True) if path.exists() else []
    t0,cpu = perf_counter(),process_time()
    rows = list(map(json.loads,(HERE/'fusion_stream.jsonl').read_text().splitlines()))
    times = Counter()
    now = process_time()
    learned = study(rows[0])
    times['inference_and_proof'] = process_time()-now
    print(learned['rounds'],learned['terms'],learned['association'],flush=True)
    with path.open('a' if write else 'r') as f:
        for i,job in enumerate(jobs(rows)):
            row = score(i,job,learned['terms'],times)
            if i==0:
                row['learning'] = learned
            line = json.dumps(row,sort_keys=True,separators=(',',':'))+'\n'
            if i<len(old):
                assert old[i]==line,i
            else:
                assert write
                f.write(line)
                f.flush()
            print(i,row['prior'],row['n'],row['live']['old'],row['live']['price'],
                  row['short']['price'],row['live']['certified'],flush=True)
        assert i==61 and len(old)<=i+1
    print(perf_counter()-t0,process_time()-cpu,getrusage(RUSAGE_SELF).ru_maxrss,dict(times))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
