"""Reference meter, independent orbit minimum and complete transfer census.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_reference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when an extra reference can be replaced
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible tables with declared extra sensor access
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import json
import sys
from access import Pilot,run
from replay_growth import parse
from growth import readout,mix

HERE = Path(__file__).resolve().parent


def worlds():
    for i,w in enumerate(product(permutations(range(3)),repeat=3)):
        yield 'teach',i,'ab',w
    p4 = [p for p in permutations(range(4)) if sum(i!=j for i,j in enumerate(p)) in (0,3)]
    p5 = [tuple(range(5))]
    for a in range(5):
        b = (a+1)%5
        p5.append(tuple(i^a^b if i in (a,b) else i for i in range(5)))
    for name,stocks,pool,n in [('four','ab',p4,4),('five','abc',p5,5)]:
        for i,w in enumerate(product(pool,repeat=n)):
            if i:
                yield name,i,stocks,w


def load_law():
    prior = json.loads((HERE/'transport_results.json').read_text())
    assert prior['five']['live']['examples']['change'][1]['stream']
    return json.loads((HERE/'transport_law.json').read_text())['native'][0]


def sid(c):
    return ord(c)-97


class Lab:
    def __init__(self,w,stocks):
        self.w,self.stocks = w,stocks
        self.inverse = [[col.index(i) for i in range(len(w))] for col in w]
        self.active = ['a']
        self.answers = {}
        self.digest = sha256()

    def buy(self,c):
        assert c in self.stocks and c not in self.active
        self.active.append(c)
        self.digest.update(('@'+c).encode())

    def read(self,c,q):
        assert c in self.active and (c,q) not in self.answers
        stack,tape,undo = [],[],[]
        for k in reversed(q):
            if k=='+':
                a,b = stack.pop(),stack.pop()
                tape[a] = self.w[tape[b]][tape[a]]
                undo.append((a,b))
                stack.append(a)
            else:
                assert k in self.stocks
                stack.append(len(tape))
                tape.append(sid(k))
        assert len(stack)==1
        bit = int(tape[stack[0]]==sid(c))
        for a,b in reversed(undo):
            tape[a] = self.inverse[tape[b]][tape[a]]
        assert tape==[sid(k) for k in reversed(q) if k!='+']
        self.digest.update((c+q+str(bit)).encode())
        self.answers[c,q] = bit
        return bit


def value(w,q,x=None):
    def go(t):
        if type(t) is str:
            return x if t=='?' else sid(t)
        return w[go(t[1])][go(t[0])]
    return go(parse(q))


def geometry(w,stocks):
    states = set(map(sid,stocks))
    while True:
        rest = {w[j][i] for i in states for j in states}-states
        if not rest:
            break
        states |= rest
    groups = [{x} for x in states]
    for j in states:
        for i in states:
            left = next(g for g in groups if i in g)
            right = next(g for g in groups if w[j][i] in g)
            if left!=right:
                left.update(right)
                groups.remove(right)
    assert all(g.intersection(map(sid,stocks)) for g in groups)
    return sorted(states),len(groups)-1


def verify(lab,r,states,minimum):
    w = lab.w
    assert lab.active==r['activated'] and len(lab.answers)==r['reads']<=25000
    assert sum(2*q.count('+') for _,q in lab.answers)==r['operations']<=2000000
    assert all(q.count('+')<=128 for _,q in lab.answers)
    r['hash'] = lab.digest.hexdigest()
    if not r['model']:
        return
    m = r['model']
    ids = [value(w,q) for q in m['samples']]
    assert sorted(ids)==states and len(lab.active)-1>=minimum
    assert [ids[i] for i in m['stocks']]==list(map(sid,lab.stocks))
    assert m['lamp']==[int(x==0) for x in ids]

    def positive(q,i):
        c,p = r['steps'][i]['probe']
        assert lab.answers[c,readout(p,q)]==1
    for i,row in enumerate(r['steps']):
        c,p = row['probe']
        assert [x for x in states if value(w,p,x)==sid(c)]==[ids[i]]
        positive(row['sample'],i)
        for j,k in enumerate(m['table'][i]):
            assert ids[k]==w[ids[j]][ids[i]]
            positive(mix(row['sample'],m['samples'][j]),k)
    for c,i in zip(lab.stocks,m['stocks']):
        positive(c,i)


def strict(w,stocks,states,r,law,memory):
    # Minimum path to disagreement with all acquired lamps and free partners.
    if not r['model']:
        return 0
    lit = set(map(sid,r['activated']))
    pairs = list(product(states,repeat=2))
    dist = {(a,b):0 for a,b in pairs if a!=b and (a in lit or b in lit)}
    while True:
        nxt = {}
        for a,b in pairs:
            if (a,b) in dist or a==b:
                continue
            ds = [dist[p] for c in states for p in
                  ((w[c][a],w[c][b]),(w[a][c],w[b][c])) if p in dist]
            if ds:
                nxt[a,b] = min(ds)+1
        if not nxt:
            break
        dist.update(nxt)

    def mask(probe):
        lamp,q = probe
        return frozenset(x for x in states if value(w,q,x)==sid(lamp))
    def depth(probe):
        _,q = probe
        t = parse(q)
        d = 0
        while type(t)!=str:
            d += 1
            t = t[0]
        assert t=='?'
        return d

    prior,valid,blocked_runs = set(lit),[],{}
    for i,s in enumerate(r['steps']):
        j = s['parent']
        x = value(w,s['sample'])
        if j is None:
            valid.append(True)
            continue
        k = depth(s['probe'])
        options = [y for y in states if y not in prior and dist.get((x,y))==k]
        prior.add(x)
        if not valid[j] or depth(r['steps'][j]['probe'])!=k-1:
            options = []
        if options and r['steps'][j]['parent'] is not None:
            if j not in blocked_runs:
                banned = mask(r['steps'][j]['probe'])
                def deny(p):
                    return mask(p) in (banned,set(states)-banned)
                lab = Lab(w,stocks)
                alt = run(lab,stocks,law,memory,blocked=deny)
                blocked_runs[j] = alt
            alt = blocked_runs[j]
            if alt['status']=='cap':
                options = []
            for step in alt['steps']:
                present = mask(step['probe'])
                options = [y for y in options if (x in present)==(y in present)]
        valid.append(bool(options))
        if options:
            s.update(strict=k,witness=[x,options[0]])
    r['ablation'] = [[j,a['status'],a['reads'],a['operations'],len(a['activated'])-1]
                     for j,a in blocked_runs.items()]
    return max(s.get('strict',0) for s in r['steps'])


def collect():
    law = load_law()
    pilot = Pilot(law)
    panels = {}
    hashes = {}
    frozen = ()
    for panel,i,stocks,w in worlds():
        if panel not in panels:
            frozen = tuple(pilot.memory)
            panels[panel] = dict(start=frozen,minimum=0,learning=[],arms={})
        data = panels[panel]
        before = tuple(pilot.memory)
        lab = Lab(w,stocks)
        main = pilot.enter(lab,stocks)
        states,lower = geometry(w,stocks)
        data['minimum'] += lower
        if main['added']:
            data['learning'].append([i,main['added']])
        arms = {'live':before,'none':(),'withhold':before,'prepay':(),
                'pairs':[mix(x,y) for x,y in product(stocks,repeat=2)]}
        if panel=='five':
            arms['frozen'] = frozen
        for arm,recipes in arms.items():
            if arm=='live':
                r = main
            else:
                lab = Lab(w,stocks)
                r = run(lab,stocks,law,recipes,arm)
            verify(lab,r,states,lower)
            paid = len(r['activated'])-1
            record = data['arms'].setdefault(arm,dict(counts=Counter(),example={},status=[]))
            c = record['counts']
            c[r['status']] += 1
            c['purchases'] += paid
            c['tried'] += len(r['used'])
            for k in ('reads','operations','query_bytes','simulations'):
                c[k] += r.get(k,0)
            if r['model']:
                c['excess'] += paid-lower
                c['minimal'] += paid==lower
            record['status'].append(str(paid) if r['model'] else r['status'][0].upper())
            if arm=='live':
                k = strict(w,stocks,states,r,law,before)
                if k>c['depth']:
                    c['depth'] = k
                    record['example'] = dict(index=i,trace=r,table=w)
                c['multi'] += k>=2
                for _,_,reads,ops,cost in r.get('ablation',[]):
                    c['ablation_reads'] += reads
                    c['ablation_ops'] += ops
                    c['ablation_paid'] += cost
            hashes.setdefault((panel,arm),sha256()).update(json.dumps([i,r],sort_keys=True).encode())
    for (panel,arm),digest in hashes.items():
        record = panels[panel]['arms'][arm]
        record['digest'] = digest.hexdigest()
        record['status'] = ''.join(record['status'])
    return dict(panels=panels,memory=pilot.memory)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('record or check with assertions enabled')
    d = collect()
    path = HERE/'access_results.json'
    text = json.dumps(d,sort_keys=True,separators=(',',':'))+'\n'
    if sys.argv[1]=='record':
        with path.open('x') as fp:
            fp.write(text)
    assert path.read_text()==text
    for group,p in d['panels'].items():
        print(group,p['minimum'],p['learning'])
        for arm,a in p['arms'].items():
            print(arm,dict(a['counts']))
