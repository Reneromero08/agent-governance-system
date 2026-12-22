"""Rebuild signed permutations, minimum distances and cut effects independently.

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
import json
from time import process_time

from audit_coframe import ROOT, CAP, PLAN, WARM, open_record, digest, pack, ARMS, RIVALS
from coframe_world import generate, interventions
from coframe import KIND, NEURAL


class Truth:
    def __init__(self, kind, d, seed):
        self.d = d
        self.g,self.sign,self.labels = generate(kind,d,seed)
        assert sorted(self.labels) == list(range(1<<d))
        for a in 'ABC':
            for k,v in enumerate(self.g[a]):
                assert self.g[a][v]==k and self.sign[a][k]==self.sign[a][v]
        self.radius = [0]+[d]* (d-1)
        for _ in range(d):
            self.radius = [min(self.radius[i],1+min(self.radius[p[i]] for p in self.g.values()))
                           for i in range(d)]
        assert max(self.radius)<d and (d<=10 or max(self.radius)>=3)
        self.normal = [hex(int(''.join(str(((x^self.labels[0])>>i)&1)
                                       for x in reversed(self.labels)),2)) for i in range(d)]
        assert len(set(self.normal))==d

    def lamp(self,w):
        # Compose signed one-based permutations in reverse physical order.
        p = list(range(1,self.d+1))
        for a in reversed(w):
            p = [(-1 if f else 1)*p[k] for k,f in zip(self.g[a],self.sign[a])]
        axis = abs(p[0])-1
        return axis, int(p[0]<0)^((self.labels[0]>>axis)&1)

    def unresolved(self,edges):
        ways = {(0,''):1}
        for _ in range(2*self.d+1):
            nxt = Counter()
            for (s,b),count in ways.items():
                for a,(dest,_) in edges[s].items():
                    if b != a:
                        nxt[dest,a] += count
            ways = nxt
            if not ways:
                break
        return (3 << (2*self.d))-sum(ways.values())

    def history(self,row,start=0,cut=None,updates=True):
        log = row['log']
        assert log[0]['word']=='' and len(log)<=1+(3*self.d+1)//2
        axes,ids,edges = [],[],[]
        prev = 3 << (2*self.d)
        for j,r in enumerate(log):
            axis,bit = self.lamp(r['word'])
            assert bit==r['sign']
            if axis not in ids:
                ids.append(axis)
                edges.append({})
            v = ids.index(axis)
            assert r['state']==v
            axes.append(axis)
            if j:
                i = r['parent']
                assert 0<=i<j and (j<start or i!=cut)
                a = r['word'][-1]
                assert log[i]['word']+a==r['word']
                u = log[i]['state']
                f = int(log[i]['sign']!=bit)
                for x,y in ((u,v),(v,u)):
                    assert edges[x].setdefault(a,[y,f])==[y,f]
                left = self.unresolved(edges)
                assert r['unresolved']==left and r['gain']==((prev-left)/prev if prev else 0.)
                prev = left
        count = len(log)-start
        assert row['bill']==dict(columns=count,scalar=count<<self.d,
             actions=sum(len(t['word']) for t in log[start:])<<(self.d+1),
             updates=(count-int(start==0)) if updates else 0,tape_failures=0)
        return axes,dict(masks=[self.normal[i] for i in ids],edges=edges,orientation=log[0]['sign'])

    def predictions(self,machine,words,signed):
        answers = []
        for w in words:
            node,sign = 0,machine['orientation']
            for a in w:
                if a not in machine['edges'][node]:
                    answers.append('-')
                    break
                node,f = machine['edges'][node][a]
                sign = (sign+int(signed)*f)%2
            else:
                axis,bit = self.lamp(w)
                answers.append('+' if self.normal[axis]==machine['masks'][node] and sign==bit else 'x')
        return ''.join(answers)

    def causal(self,log,axes,cert):
        first,children,strict,full = {},{}, {},{}
        for i,k in enumerate(axes):
            if not i or k in axes[:i]:
                continue
            # Compare signatures directly with the first worker.
            j = next(j for j,x in enumerate(self.labels)
                     if all(((x^self.labels[0])>>u)&1==0 for u in axes[:i])
                     and ((x^self.labels[0])>>k)&1)
            dist = min(r for v,r in enumerate(self.radius) if ((self.labels[j]^self.labels[0])>>v)&1)
            first[str(i)] = [j,dist,self.radius[k]]
            if dist==len(log[i]['word']):
                strict[i]=1
            if self.radius[k]==len(log[i]['word']):
                full[i]=1
            p = log[i]['parent']
            if p:
                children.setdefault(p,[]).append(i)
        assert first==cert['first']
        assert set(cert['forks'])==set(map(str,children))
        edges = []
        for i in sorted(children):
            trials = cert['forks'][str(i)]
            def replay(mode):
                row = trials[mode]
                assert row['log'][:i+1]==log[:i+1]
                return self.history(row,i+1,i if mode=='operand' else None)[0]
            operand,weight = replay('operand'),replay('weight')
            for k in children[i]:
                j = first[str(k)][0]
                def tied(active):
                    return all(((self.labels[0]^self.labels[j])>>u)&1==0 for u in active)
                s = i in strict and k in strict and tied(operand)
                f = i in full and k in full and axes[k] not in operand
                if s:
                    strict[k] = strict[i]+1
                if f:
                    full[k] = full[i]+1
                edges.append(dict(parent=i,child=k,lost=tied(operand),weight=tied(weight),
                                  strict=s,axis=f,axis_weight=axes[k] not in weight))
        assert edges==cert['links']
        assert max(strict.values(),default=0)==cert['depth']
        assert max(full.values(),default=0)==cert['axis_depth']
        assert any(e['strict'] and e['weight'] for e in edges)==cert['weight']

def verify():
    assert __debug__
    t = process_time()
    cfg,cap,pairs = [json.loads(p.read_bytes()) for p in
                      (CAP,ROOT/'coframe_capability.result.json',ROOT/'coframe_pairs.json')]
    assert cap['plan_sha256']==digest(CAP.read_bytes())
    assert pairs['plan_sha256']==digest(PLAN.read_bytes())
    weights = open_record((ROOT/'reflex_warm.holo').read_bytes(),WARM,'compass.reflex.v1')['weights']
    warm = digest(pack(weights))
    src = warm
    setup = Counter()
    for key in ['training']+cfg['holdouts']:
        training = key=='training'
        if training:
            family = kind = key
            d,n,number = cfg['training']
            states = dict(live=warm,rename=warm)
        else:
            _,family,number = key.split('_')
            kind,d,n = family[:-2],int(family[-2:]),cfg['devices']
            states = dict(live=src,rename=src,source=src,frozen=src,warm=warm)
        totals,bills,depth,axes = Counter(),{},[],[]
        unsigned = mediated = 0
        lines = (ROOT/('coframe_'+family+'.jsonl')).read_bytes().splitlines()
        assert len(lines)==n
        for j,line in enumerate(lines):
            seed = 1000*int(number)+j
            world = Truth(kind,d,seed)
            ep = json.loads(line)
            rows = ep['rows']
            assert rows['live']==rows['rename']
            if not training:
                words = interventions(seed,d,cfg['tests'])
                assert len(set(words))==64 and digest(pack(words))==ep['test_pin']
                assert all(2*d<len(w)<=3*d and all(x!=y for x,y in zip(w,w[1:])) for w in words)
                assert set(rows)==set(ARMS) and ep['literal']==0
            for a,row in rows.items():
                active,model = world.history(row,updates=a in NEURAL and a!='frozen')
                if a in states:
                    assert row['incoming']==states[a]
                    if a in ('live','rename'):
                        states[a] = row['outgoing']
                    if a=='frozen':
                        assert row['incoming']==row['outgoing']
                if a=='live':
                    last = model
                if training:
                    if a=='live':
                        setup.update(row['bill'])
                    continue
                if a=='live':
                    c = ep['cert']
                    world.causal(row['log'],active,c)
                    depth.append(c['depth'])
                    axes.append(c['axis_depth'])
                    mediated += c['weight']
                    assert ep['unsigned']==world.predictions(model,words,False)
                    unsigned += ep['unsigned'].count('+')
                assert all(len(r['word'])<min(map(len,words)) for r in row['log'])
                assert world.predictions(model,words,True)==row['answers'] and 'x' not in row['answers']
                totals[a] += row['answers'].count('+')
                bills.setdefault(a,Counter(setup if a in ('live','rename','source','frozen') else {})).update(row['bill'])
        raw = (ROOT/('coframe_'+family+'.holo')).read_bytes()
        state = open_record(raw,rows['live']['pin'],KIND)
        assert state['machine']==last and digest(pack(state['weights']))==states['live']
        if training:
            src = states['live']
            continue
        s,p = cap['strata'][key],pairs['rows'][key]
        assert s['wins']==totals and s['bills']==bills and s['depth']==depth and s['axes']==axes
        assert s['values']==dict(composition=totals['live'],orientation=totals['live']-unsigned,
                 strict_depth=sum(v>=3 for v in depth),axis_depth=sum(v>=3 for v in axes),
                 weight_link=mediated,transfer=totals['source']-totals['warm'],
                 learning=totals['live']-max(totals['direct'],totals['frozen']))
        assert s['best']==max(RIVALS,key=totals.get) and s['unsigned']==unsigned
        for role,a in [('candidate','live'),('baseline',s['best'])]:
            assert p[role]==dict(value=totals[a],costs=bills[a])
        assert p['signal']==totals['live']-unsigned and p['noise']==0 and p['valid']
        assert s['checks']=={k:s['values'][k]>=v for k,v in cfg['criteria'].items()}
        print(key,'verified hidden maps, forecast signs, cut depths and costs')
    assert cap['verdict']=={k:all(s['checks'][k] for s in cap['strata'].values())
                            for k in cfg['criteria']}
    print('verification CPU',process_time()-t)


if __name__=='__main__':
    verify()
