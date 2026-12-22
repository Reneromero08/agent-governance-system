"""Rebuild predictions, split witnesses and successive missing transitions independently.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_continuations.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, falsifying partition closure and reusing experimental continuations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
import json
from time import process_time
from itertools import product
from audit_continuations import (ROOT,CAP,PLAN,WARM,open_record,digest,pack,ARMS,
                                 STREAM,NEURAL,RIVALS)
from coframe_world import interventions
from coframe import KIND
from verify_coframe import Truth
from continuation_flow import gains


def regression():
    net = ((1,-1,0),(0,-1,-1))
    for block in (None,(0,0,1),(0,2,0)):
        def measure(move):
            value = count = 0
            for word in product(range(3),repeat=7):
                if any(x==y for x,y in zip(word,word[1:])):
                    continue
                x = 0
                for a in word:
                    if block and block[1]==a and x in (block[0],block[2]):
                        break
                    if move and a==move[1] and x in (move[0],move[2]):
                        x = move[0]+move[2]-x
                    elif x<len(net) and net[x][a]>=0:
                        x = net[x][a]
                    else:
                        break
                    value += 1
                else:
                    count += 1
            return value,count
        moves = ((0,1,0),(0,1,2),(1,2,1),(1,1,2))
        base = measure(None)
        for move,pair in zip(moves,gains(net,moves,3,block),strict=True):
            assert pair==tuple(x-y for x,y in zip(measure(move),base))


class Audit(Truth):
    def history(self,row,start=0,cut=None,updates=True):
        log = row['log']
        charged = row['bill']['updates']
        count = sum('split' in r or 'proposal' in r for r in log[start:])
        assert charged==row.get('updates',0)==(count if updates else 0)
        if 'examples' in row:
            assert row['examples']==(sum(r.get('examples',0) for r in log[start:]) if updates else 0)
        return super().history(dict(row,bill=dict(row['bill'],updates=0)),start,cut,False)

    def claims(self,log,active):
        mask = 0
        for i,(r,axis) in enumerate(zip(log,active)):
            if i:
                assert 0<=r['split']<=1
                new = axis not in active[:i]
                assert new==(r['witness'] is not None)
                if new:
                    j = next(k for k,t in enumerate(self.labels) if
                             not ((t^self.labels[0]) & mask) and ((t^self.labels[0])>>axis)&1)
                    assert j==r['witness']
                parent = active[r['parent']]
                first = active.index(parent)
                second = active.index(axis)
                expected = i-first + (i-second if parent!=axis else 0)
                assert expected==r['examples']
            mask |= 1<<axis

    def trace(self,ep,words):
        log = ep['rows']['live']['log']
        def table(rows):
            known = {}
            for j,r in enumerate(rows[1:],1):
                a = r['word'][-1]
                src = self.lamp(r['word'][:-1])[0]
                dst = self.lamp(r['word'])[0]
                assert (src,a) not in known
                known[src,a] = known[dst,a] = j
            return known
        order = table(log)
        cuts = {}
        assert set(ep['cuts'])==set(map(str,range(1,len(log)-1)))
        for key,t in ep['cuts'].items():
            i = int(key)
            rows = log[:i+1]+t['suffix']
            _,machine = self.history(dict(t,log=rows),i+1)
            cuts[i] = table(rows),machine
        routes,causes = {},[]
        for k,(w,answer) in enumerate(zip(words,ep['rows']['live']['answers'],strict=True)):
            if answer!='+':
                continue
            x = 0
            path = []
            for a in w:
                path.append((x,a))
                x = self.g[a][x]
            # Each new blocker is the first unlearned transition at that time.
            step = 0
            runs = []
            while True:
                edge = next((e for e in path if order[e]>step),None)
                if edge is None:
                    break
                if step and edge not in cuts[step][0]:
                    assert self.predictions(cuts[step][1],[w],True)=='-'
                    runs[-1].append(order[edge])
                else:
                    runs.append([order[edge]])
                step = order[edge]
            routes[str(k)] = runs
            causes.extend(log[j] for run in runs if len(run)>=3 for j in run[:-1])
        assert ep['routes']==routes
        return dict(broken=len({r['state'] for r in log})-1,route=bool(causes),
                    return_route=any(t['witness'] is None for t in causes),
                    refutation_route=any((t['split']<.5)==(t['witness'] is not None) for t in causes))

def verify():
    assert __debug__
    regression()
    t = process_time()
    cfg,cap,pairs = [json.loads(p.read_bytes()) for p in
                      (CAP,ROOT/'continuations_capability.result.json',ROOT/'continuations_pairs.json')]
    assert cap['plan_sha256']==digest(CAP.read_bytes())
    assert pairs['plan_sha256']==digest(PLAN.read_bytes())
    weights = open_record((ROOT/'reflex_warm.holo').read_bytes(),WARM,'compass.reflex.v1')['weights']
    warm = digest(pack(weights))
    src = {}
    setup = {a:Counter() for a in STREAM}
    for key in ['training']+cfg['holdouts']:
        training = key=='training'
        if training:
            family = kind = key
            d,n,number = cfg['training']
            states = dict.fromkeys(STREAM,warm)
        else:
            _,family,number = key.split('_')
            kind,d,n = family[:-2],int(family[-2:]),cfg['devices']
            states = dict(src,source=src['live'],frozen=src['live'],warm=warm)
        totals,bills,depth,axes = Counter(),{},[],[]
        mediated = 0
        metrics = Counter()
        lines = (ROOT/('continuations_'+family+'.jsonl')).read_bytes().splitlines()
        assert len(lines)==n
        for j,line in enumerate(lines):
            seed = 1000*int(number)+j
            world = Audit(kind,d,seed)
            ep = json.loads(line)
            rows = ep['rows']
            assert rows['live']==rows['rename']
            if training:
                assert set(rows)==set(STREAM)
            else:
                words = interventions(seed,d,cfg['tests'])
                assert len(set(words))==64 and digest(pack(words))==ep['test_pin']
                assert all(2*d<len(w)<=3*d and all(x!=y for x,y in zip(w,w[1:])) for w in words)
                assert set(rows)==set(ARMS)
            for a,row in rows.items():
                active,model = world.history(row,updates=(a in NEURAL or a=='coverage') and a!='frozen')
                if a in states:
                    assert row['incoming']==states[a]
                    if a in STREAM:
                        states[a] = row['outgoing']
                    if a=='frozen':
                        assert row['incoming']==row['outgoing']
                if a=='live':
                    last = model
                    world.claims(row['log'],active)
                if training:
                    setup[a].update(row['bill'])
                    continue
                if a=='live':
                    c = ep['cert']
                    world.causal(row['log'],active,c)
                    metrics.update(world.trace(ep,words))
                    depth.append(c['depth'])
                    axes.append(c['axis_depth'])
                    mediated += c['weight']
                assert all(len(r['word'])<min(map(len,words)) for r in row['log'])
                assert world.predictions(model,words,True)==row['answers'] and 'x' not in row['answers']
                totals[a] += row['answers'].count('+')
                start = setup.get(a,setup['live'] if a in ('source','frozen') else {})
                bills.setdefault(a,Counter(start)).update(row['bill'])
        raw = pack(json.loads((ROOT/('continuations_'+family+'.packet.json')).read_bytes())['holo'])
        state = open_record(raw,rows['live']['pin'],KIND)
        assert state['machine']==last and digest(pack(state['weights']))==states['live']
        if training:
            src = states
            continue
        s,p = cap['strata'][key],pairs['rows'][key]
        assert s['wins']==totals and s['bills']==bills and s['depth']==depth and s['axes']==axes
        assert s['values']==dict(**metrics,intervention=totals['live']-totals['terminal'],
                 strict_depth=sum(v>=3 for v in depth),axis_depth=sum(v>=3 for v in axes),
                 weight_link=mediated,transfer=totals['source']-totals['warm'],
                 learning=totals['live']-max(totals['equal'],totals['inverse'],totals['frozen']))
        assert s['best']==max(RIVALS,key=totals.get)
        for role,a in [('candidate','live'),('baseline',s['best'])]:
            assert p[role]==dict(value=totals[a],costs=bills[a])
        assert p['signal']==max(0,totals['live']-totals['terminal']) and p['noise']==0 and p['valid']
        assert s['checks']=={k:s['values'][k]>=v for k,v in cfg['criteria'].items()}
        print(key,'verified splits, causal routes, hidden maps, signs, cut depths and costs')
    assert cap['verdict']=={k:all(s['checks'][k] for s in cap['strata'].values())
                            for k in cfg['criteria']}
    print('verification CPU',process_time()-t)


if __name__=='__main__':
    verify()
