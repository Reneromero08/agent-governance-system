"""Frozen transfer, separate agreement oracle and all-start execution.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_tally.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving recursive decision costs from self-generated subproblems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time,perf_counter

from audit_lantern import Device
from lantern import calibrate
from lantern_reference import library
from tally import Game,Scholar,solve

HERE = Path(__file__).resolve().parent


def scramble(rng,cols,lamp,goal,kind):
    n = len(lamp)
    keys = rng.sample(range(n),n)
    def rename(t):
        result = bytearray(n)
        for i,y in enumerate(t):
            result[keys[i]] = keys[y]
        return bytes(result)
    rng.shuffle(cols)
    inverse = rng.randrange(2)
    bulb = bytes(int(lamp[keys.index(i)]) ^ inverse for i in range(n))
    return tuple(map(rename,cols)),bulb,rename(goal),n,kind,None


def stream(train):
    rng = Random(921315 if train else 921316)
    sizes = [(8,3,3),(10,4,3),(12,4,4)] if train else [(24,6,5),(48,9,6),(72,12,7)]
    panel = []
    for n,b,h in sizes:
        for _ in range(2 if train else 3):
            cols = [list(range(n)) for _ in range(2)]
            for i in range(n-1):
                cols[i%2][i],cols[i%2][i+1] = i+1,i
            goal = list(range(n))
            i,j = rng.sample(range(n),2)
            goal[i],goal[j] = j,i
            panel.append(scramble(rng,cols,[x==0 for x in range(n)],goal,'path'))
            cells = list(range(b*h))
            cols = [[((d-x//h)%b)*h+x%h for x in cells] for d in (0,1)]
            cols += [[x//h*h+(d-x%h)%h for x in cells] for d in (0,1)]
            dest = rng.sample(range(b),b)
            goal = []
            for y in dest:
                shift,sign = rng.randrange(h),rng.choice((-1,1))
                goal.extend(y*h+(shift+sign*z)%h for z in range(h))
            panel.append(scramble(rng,cols,[x<h for x in cells],goal,'product'))
    rng.shuffle(panel)
    yield from panel
    if train:
        return
    old = json.loads((HERE/'lantern_stream.jsonl').read_text().splitlines()[19])
    yield (tuple(map(bytes,old['model'])),bytes(old['lamp']),bytes(old['tasks'][0]['goal']),
           60,'history',old['tasks'][0]['live'])
    rng = Random(921317)
    for n in (8,10,12):
        cols = [[(d-x)%n for x in range(n)] for d in (0,1)]
        yield scramble(rng,cols,[x<2 for x in range(n)],rng.sample(range(n),n),'adverse')


def oracle(cols,lamp,goal,radius):
    n = len(lamp)
    words = library(n,cols)
    assert len(words)<=2048
    universe = frozenset(range(n))
    answers,actions = {},{}
    for a,w in words.items():
        if len(w)<=radius:
            answers.setdefault(frozenset(x for x in universe if lamp[a[x]]),w)
        actions.setdefault(frozenset(x for x in universe if goal[x]==a[x]),w)
    @lru_cache(None)
    def exact(S):
        if any(S<=A for A in actions):
            return 0
        return min((1+max(exact(S & q),exact(S-q)) for q in answers if S&q and S-q),
                   default=n+1)
    info = dict(actions=len(words),questions=len(answers))
    if n<=12:
        info['recursion'] = exact(universe)
        info['states'] = exact.cache_info().currsize
    groups = {frozenset(y for y in universe if all((x in q)==(y in q) for q in answers))
              for x in universe}
    info['atoms'] = len(groups)
    tests = {}
    for q,w in answers.items():
        if q in groups:
            tests[q] = (w,1)
        elif universe-q in groups:
            tests[universe-q] = (w,0)
        elif q and universe-q:
            return info,None
    # A reply that isolates an atom allows a direct terminal action.
    local = {s:next(w for a,w in actions.items() if s<=a) for s in groups}
    choices = []
    for a,w in actions.items():
        exceptional = [s for s in groups if not s<=a]
        if all(s in tests for s in exceptional):
            choices.append((len(exceptional),sum(len(tests[s][0]) for s in exceptional),w,exceptional))
    k,_,w,exceptions = min(choices,key=lambda t:t[:3])
    tree = {'act':w}
    for s in sorted(exceptions,key=lambda c:(len(tests[c][0]),tests[c][0]),reverse=True):
        q,yes = tests[s]
        pair = [tree,{'act':local[s]}]
        tree = dict(ask=q,children=pair if yes else pair[::-1])
    info.update(direct=k,comparisons=len(actions)*len(groups))
    assert info.get('recursion',k)==k
    return info,tree


def replay(cols,lamp,goal,radius,tree):
    def storage(t):
        if 'act' in t:
            assert len(t['act']) <= 4096
            return len(t['act']),1
        assert len(t['ask']) <= min(4096,radius)
        a,b = map(storage,t['children'])
        return len(t['ask'])+a[0]+b[0],1+a[1]+b[1]
    cost,nodes = storage(tree)
    bills = []
    for start in range(len(goal)):
        x,policy = start,tree
        reads = probes = 0
        while 'ask' in policy:
            w = policy['ask']
            for p in w:
                x = cols[p][x]
            y = lamp[x]
            for p in reversed(w):
                x = cols[p][x]
            assert x == start
            reads += 1
            probes += 2*len(w)
            policy = policy['children'][y]
        for p in policy['act']:
            x = cols[p][x]
        assert x==goal[start]
        bills.append((reads,probes,len(policy['act'])))
    worst = max(b+c for a,b,c in bills)
    peak = max(a for a,b,c in bills)
    assert worst<=100000 and peak<=len(goal)
    return dict(reads=peak,moves=worst,total=sum(a for a,b,c in bills),
                probing=sum(b for a,b,c in bills),final=sum(c for a,b,c in bills),
                nodes=nodes,symbols=cost)


def play(school,board,i,train,arms,timers):
    cols,lamp,goal,radius,kind,old = board
    device = Device(cols,lamp)
    now = process_time()
    measured,sensor = calibrate(device)
    assert (measured,sensor)==(cols,lamp) and not device.x
    assert all(c[y]==x for c in cols for x,y in enumerate(c))
    game = Game(measured,sensor,goal,radius)
    timers['collect'] += process_time()-now
    r = dict(i=i,n=len(lamp),train=train,kind=kind,radius=radius,
             goal=list(goal),cols=list(map(list,cols)),lamp=list(lamp),paid=dict(device.bill))
    if train:
        now = process_time()
        r['study'] = school.challenge(game,921400+i)
        timers['learn'] += process_time()-now
        arms = {'live':next(iter(school.live),None)}
    for key,e in arms.items():
        now = process_time()
        a = solve(game,e)
        timers[key] += process_time()-now
        a['rule'] = e
        r[key] = a
    now = process_time()
    info,tree = oracle(cols,lamp,goal,radius)
    timers['oracle'] += process_time()-now
    assert info['actions']==len(game.actions) and info['questions']==len(game.probes)
    r['reference'] = info
    best = info.get('direct',info.get('recursion'))
    assert best is not None
    now = process_time()
    if tree:
        r['direct'] = replay(cols,lamp,goal,radius,tree)
        assert best==r['direct']['reads']
    if old:
        r['previous'] = replay(cols,lamp,goal,radius,old['tree'])
        assert r['previous']['reads']==27 and r['previous']['moves']==1723
    for key in arms:
        a = r[key]
        if a['status']=='plan':
            receipt = replay(cols,lamp,goal,radius,a['tree'])
            a['receipt'] = receipt
            assert best<=receipt['reads']
            if a['lower']:
                assert a['prediction']<=best
            a['certified'] = a['lower'] and a['prediction']==receipt['reads']
        else:
            assert a['status']=='no_rule' or best>len(lamp)
    r['acquisition'] = dict(game.acquisition)
    timers['verify'] += process_time()-now
    return r


def run(write):
    path = HERE/'tally_stream.jsonl'
    old = path.read_text().splitlines(True) if path.exists() else []
    start,cpu = perf_counter(),process_time()
    school,timers = Scholar(),Counter()
    i = 0
    with path.open('a' if write else 'r') as f:
        for train in (True,False):
            arms = {}
            if not train:
                live = next(iter(school.live),None)
                arms = dict(live=live,cold=school.all[0],
                            physical=next(iter(school.filter([e for e in school.all if e[-1]=='point'])),None),
                            corrupted=next(iter(school.filter(school.all,True)),None),
                            erase=live[:-1]+('point',) if live else None)
                print('transfer rules',arms,flush=True)
            for case in stream(train):
                r = play(school,case,i,train,arms,timers)
                line = json.dumps(r,sort_keys=True,separators=(',',':'))+'\n'
                if i<len(old):
                    assert old[i]==line,i
                else:
                    assert write
                    f.write(line)
                    f.flush()
                a = r['live']
                print(i,r['kind'],len(r.get('study',{}).get('questions',[])),
                      a['rule'] if train else '',a.get('prediction'),a.get('receipt',{}).get('reads'),
                      a.get('certified'),r['reference'].get('direct'),flush=True)
                i += 1
    assert i==34 and len(old)<=i
    print(perf_counter()-start,process_time()-cpu,getrusage(RUSAGE_SELF).ru_maxrss,dict(timers))


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
