"""Reconstruct and check rival models with a separate forward walk recurrence.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_rivals.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating signed countermodels from ambiguous experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from collections import Counter
from time import process_time
import numpy as np

from audit_rivals import (ROOT, CAP, PLAN, WARM, open_record, digest, pack, ARMS,
                          STREAM, NEURAL, RIVALS, DIRECT)
from coframe_world import interventions
from coframe import KIND
from rival_worlds import complete
from verify_coframe import Truth


def count(edges,u,a,v,h):
    paths = {(0,'',False):(1,'')}
    for _ in range(h):
        nxt = {}
        for (x,last,odd),(n,word) in paths.items():
            for b in 'ABC':
                if b==last:
                    continue
                marked = b==a and x in (u,v)
                if marked:
                    y = u+v-x
                elif x<len(edges) and b in edges[x]:
                    y = edges[x][b][0]
                else:
                    continue
                k = (y,b,odd!=marked)
                old,least = nxt.get(k,(0,word+b))
                nxt[k] = (old+n,min(least,word+b))
        paths = nxt
    hits = [p for k,p in paths.items() if k[2]]
    return sum(n for n,_ in hits),min((w for _,w in hits),default=None)


def reply(m,w):
    x,s = 0,m['orientation']
    for b in w:
        x,f = m['edges'][x][b]
        s = (s+f)%2
    return [m['masks'][x],s]


def consistent(m,log,d):
    edges = m['edges']
    assert len(edges)==len(m['masks'])==d
    seen = {0}
    for _ in range(d):
        seen.update([y for i in seen for y,_ in edges[i].values()])
    assert len(seen)==d
    for i,t in enumerate(edges):
        assert set(t)==set('ABC')
        assert len({y for y,_ in t.values() if y!=i})==sum(y!=i for y,_ in t.values())
        for b,(y,s) in t.items():
            assert edges[y][b]==[i,s] and s in (0,1)
    cols = [np.unpackbits(np.frombuffer(int(c,16).to_bytes(1<<(d-3),'little'),
            dtype=np.uint8),bitorder='little') for c in m['masks']]
    labels = (1<<np.arange(d)) @ np.asarray(cols)
    assert len(np.unique(labels))==1<<d
    for r in log:
        assert reply(m,r['word'])==[m['masks'][r['state']],r['sign']]


class Audit(Truth):
    def history(self,row,start=0,cut=None,updates=True):
        charge = row['bill']['updates']
        assert charge==(sum('proposal' in r for r in row['log'][start:]) if updates else 0)
        assert charge==row.get('updates',0)
        return super().history(dict(row,bill=dict(row['bill'],updates=0)),start,cut,False)

    def proposals(self,log,actual):
        edges = [{}]
        for i,r in enumerate(log[1:],1):
            w,p = r['word'],r['proposal']
            parent = log[r['parent']]
            u,a,v = parent['state'],w[-1],p['destination']
            assert a not in edges[u]
            opts,prob = p['options'],p['probabilities']
            assert len(prob)==len(set(opts))==len(opts) and opts==sorted(opts)
            assert v in opts and r['state'] in opts and all(x>0 for x in prob)
            assert abs(sum(prob)-1)<1e-9
            odd,long = count(edges,u,a,v,2*self.d+1)
            q = long or w
            assert odd==p['odd'] and q==p['challenge']
            prefix = dict(edges=edges,masks=actual['masks'][:len(edges)],
                          orientation=log[0]['sign'])
            models = [complete(prefix,u,a,v,self.d,f) for f in (0,1)]
            for m in models:
                consistent(m,log[:i],self.d)
            replies = [[reply(m,t) for t in (w,q)] for m in models]
            for (x,s),(y,t) in zip(*replies):
                assert x==y and s!=t
            assert digest(pack(dict(models=models,word=w,challenge=q,replies=replies)))==p['pledge']
            hits = [j for j,(pred,_) in enumerate(replies) if pred==reply(actual,w)]
            assert hits==r['matched']
            assert r['settled']==bool(long and hits and r['state']==v)
            y = r['state']
            if y==len(edges):
                edges.append({})
            f = parent['sign']^r['sign']
            edges[u][a],edges[y][a] = [y,f],[u,f]
            if r['settled']:
                assert reply(dict(actual,edges=edges),q)==replies[hits[0]][1]
                assert self.predictions(actual,[q],True)=='+'
        assert actual['edges']==edges

def regression():
    from itertools import product
    from rival_worlds import census, witness
    tests = 0
    for net,moves in [
            (((-1,0,0),),((0,0,0),)),
            (((-1,-1,0),),((0,0,0),(0,1,1))),
            (((1,-1,0),(0,-1,-1)),((0,1,1),(1,2,1),(1,2,2)))]:
        for d in (3,4):
            h = 2*d+1
            for (u,k,v),result in zip(moves,census(net,moves,d),strict=True):
                edges = [{b:[y,0] for b,y in zip('ABC',row) if y>=0} for row in net]
                hits,valid = [],0
                for w in product('ABC',repeat=h):
                    if any(x==y for x,y in zip(w,w[1:])):
                        continue
                    x,odd = 0,False
                    for b in w:
                        if b=='ABC'[k] and x in (u,v):
                            x,odd = u+v-x,not odd
                        elif x<len(edges) and b in edges[x]:
                            x = edges[x][b][0]
                        else:
                            break
                    else:
                        valid += 1
                        if odd:
                            hits.append(''.join(w))
                first = min(hits,default=None)
                assert result==(len(hits),valid)
                assert first==witness(net,u,k,v,h)
                assert count(edges,u,'ABC'[k],v,h)==(len(hits),first)
                tests += 1
    print(tests,'synthetic walk checks passed')


def verify():
    assert __debug__
    regression()
    t = process_time()
    cfg,cap,pairs = [json.loads(p.read_bytes()) for p in
                      (CAP,ROOT/'rivals_capability.result.json',ROOT/'rivals_pairs.json')]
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
        resolved = recursive = mediated = 0
        lines = (ROOT/('rivals_'+family+'.jsonl')).read_bytes().splitlines()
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
                active,model = world.history(row,updates=a in NEURAL and a!='frozen')
                if a in states:
                    assert row['incoming']==states[a]
                    if a in STREAM:
                        states[a] = row['outgoing']
                    if a=='frozen':
                        assert row['incoming']==row['outgoing']
                if a=='live':
                    last = model
                if a=='live':
                    world.proposals(row['log'],model)
                    wins = {i:r['proposal']['challenge'] for i,r in enumerate(row['log']) if r.get('settled')}
                    resolved += len(wins)
                    recursive += any(wins.get(row['log'][i]['parent'],q)!=q for i,q in wins.items())
                if training:
                    setup[a].update(row['bill'])
                    continue
                if a=='live':
                    c = ep['cert']
                    world.causal(row['log'],active,c)
                    depth.append(c['depth'])
                    axes.append(c['axis_depth'])
                    mediated += c['weight']
                assert all(len(r['word'])<min(map(len,words)) for r in row['log'])
                assert world.predictions(model,words,True)==row['answers'] and 'x' not in row['answers']
                totals[a] += row['answers'].count('+')
                start = setup.get(a,setup['live'] if a in ('source','frozen') else {})
                bills.setdefault(a,Counter(start)).update(row['bill'])
        raw = pack(json.loads((ROOT/('rivals_'+family+'.packet.json')).read_bytes())['holo'])
        state = open_record(raw,rows['live']['pin'],KIND)
        assert state['machine']==last and digest(pack(state['weights']))==states['live']
        if training:
            src = states
            continue
        s,p = cap['strata'][key],pairs['rows'][key]
        assert s['wins']==totals and s['bills']==bills and s['depth']==depth and s['axes']==axes
        assert s['values']==dict(resolved=resolved,recursive=recursive,intervention=totals['live']-totals['gap'],
                 strict_depth=sum(v>=3 for v in depth),axis_depth=sum(v>=3 for v in axes),
                 weight_link=mediated,transfer=totals['source']-totals['warm'],
                 learning=totals['live']-max(totals['equal'],totals['cyclic'],totals['frozen']))
        assert s['best']==max(RIVALS,key=totals.get)
        for role,a in [('candidate','live'),('baseline',s['best'])]:
            assert p[role]==dict(value=totals[a],costs=bills[a])
        assert p['signal']==max(0,totals['live']-totals['gap']) and p['noise']==0 and p['valid']
        assert s['checks']=={k:s['values'][k]>=v for k,v in cfg['criteria'].items()}
        print(key,'verified pledges, hidden maps, signs, cut depths and costs')
    assert cap['verdict']=={k:all(s['checks'][k] for s in cap['strata'].values())
                            for k in cfg['criteria']}
    print('verification CPU',process_time()-t)


if __name__=='__main__':
    verify()
