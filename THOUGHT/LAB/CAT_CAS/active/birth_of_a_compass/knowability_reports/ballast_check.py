"""Independent signed-support bitsets. No planner or meter imports.

FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from pathlib import Path
from random import Random
import json
import sys

ROOT = Path(__file__).resolve().parent
ARMS = 'live largest near cheap neg'.split()


def norm(x):
    return max(map(abs,x))


def fixtures():
    for d,seed in enumerate((998101,998201,998301)):
        rng = Random(seed)
        alphabet = ([[-1],[1]],[[-1,-1],[-1,1],[1,-1],[1,1]],
                    [[-1,0],[0,-1],[0,1],[1,0]])[d]
        for _ in range(24):
            a = [[0]*(1+(d!=0)) for _ in range(4)]
            for _ in range(14):
                base = 1<<rng.randrange(4 if d else 7)
                x = base+rng.randrange(base)
                if d==0:
                    a.append([x])
                else:
                    y = rng.randrange(2*x+1)-x
                    if rng.getrandbits(1):
                        x,y = y,x
                    if rng.getrandbits(1):
                        x = -x
                    a.append([x+y,x-y] if d==1 else [x,y])
            rng.shuffle(a)
            yield a,[alphabet[rng.randrange(len(alphabet))] for _ in a]


class Audit:
    def __init__(self,e):
        self.a = e['offsets']
        self.t = e['target']
        self.errors = e['errors']
        assert self.t==list(map(norm,self.a)).index(max(map(norm,self.a)))
        self.d = len(self.a[0])
        # Encode the two-dimensional grid at a job-specific stride, with
        # one bit per vector. Include both the queried offset and all loads.
        width = 1+2*sum(abs(x[0])+1 for x in self.a)
        def key(row):
            return row[0]+(width*row[1] if self.d==2 else 0)
        self.bias = list(map(key,self.a))
        self.loads = [x+key(y) for x,y in zip(self.bias,self.errors)]
        z = sum(map(abs,self.loads))+max(map(abs,self.bias))
        self.origin = 1<<z
        self.bits = [1<<(z+x) for x in self.bias]

    def add(self,mask,i):
        x = abs(self.loads[i])
        return (mask<<x) | (mask>>x)

    def rounds(self,known=(),omit=None):
        ranks = {i:0 for i in known}
        mask = self.origin
        for i in known:
            mask |= self.add(mask,i)
        for r in range(1,20):
            current = [j for j,b in enumerate(self.bits)
                       if j not in ranks and j!=omit and mask&b]
            if not current:
                return ranks
            for j in current:
                mask |= self.add(mask,j)
                ranks[j] = r
        raise AssertionError

    def menu(self,layers,known):
        choices = {}
        for cost,mask in enumerate(layers,1):
            for j,b in enumerate(self.bits):
                if j not in known and mask&b:
                    choices.setdefault(j,cost)
        return choices

    def inspect(self,row,mode,w,ranks):
        prefix = []
        swaps = []
        layers = [self.origin]
        spent = 0
        target = self.t
        for recipe,answer in row['log']:
            pick = recipe[-1]-1
            assert len(set(map(abs,recipe)))==len(recipe)
            assert all(abs(x)-1 in prefix for x in recipe[:-1])
            assert answer==[(-1 if mode=='neg' else 1)*x for x in self.errors[pick]]
            assert self.bias[pick]+sum((1 if x>0 else -1)*self.loads[abs(x)-1]
                                       for x in recipe[:-1])==0
            menu = self.menu(layers,prefix)
            assert menu[pick]==len(recipe)
            m = max(1,max(map(norm,self.a)))
            def priority(j):
                x,y = self.a[j],self.a[target]
                distance = min(sum(abs(a+b*s) for a,b in zip(x,y)) for s in (-1,1))
                vec = [norm(x)/m,sum(map(abs,x))/m,-distance/m,-menu[j]/18,
                       -abs(x[0]*y[-1]-x[-1]*y[0])/(m*m)]
                return sum(a*b for a,b in zip(w,vec)),-j
            assert pick==(target if target in menu else max(menu,key=priority))
            if mode=='live' and target in ranks and pick!=target:
                actual = self.rounds(prefix+[pick])[target]
                for j in sorted(menu):
                    if j!=pick and menu[j]==menu[pick]:
                        delay = self.rounds(prefix+[j])[target]-actual
                        swaps.append([len(prefix),pick,j,actual,delay])
            layers = [layers[0]]+[old | self.add(layer,pick) for old,layer in zip(layers[1:]+[0],layers)]
            spent += len(recipe)
            prefix.append(pick)
            if self.d==1:
                reach = sum(abs(self.loads[j]) for j in prefix)
                assert self.combined(layers).bit_count()==2*reach+1
        assert len(prefix)==row['reads']<=18 and spent==row['contacts']<=171
        assert row['total']==spent+4*self.d*len(prefix)
        assert row['solved']==(target in ranks)
        if target in ranks:
            assert prefix[-1]==target
        else:
            assert set(prefix)==set(ranks)
        return swaps

    @staticmethod
    def combined(layers):
        total = 0
        for layer in layers:
            total |= layer
        return total

    def chain(self,log,ranks):
        if self.t not in ranks:
            return [],[]
        omit = {j:self.rounds(omit=j) for j in ranks}
        necessary = [j for j in omit if self.t not in omit[j]]
        paths = {}
        for recipe,_ in log:
            j = recipe[-1]-1
            if j in necessary:
                paths[j] = max([[]]+[paths[i] for i in (abs(x)-1 for x in recipe[:-1])
                                      if i in paths and j not in omit[i]],key=len)+[j]
        return necessary,paths[self.t]


def main(mode):
    assert __debug__ and mode in ('record','check')
    events = list(map(json.loads,(ROOT/'ballast_stream.jsonl').read_text().splitlines()))
    assert len(events)==72
    audit = []
    weights = [[1,0,0,0,0],[1,0,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[1,0,0,0,0]]
    for i,(e,(a,errors)) in enumerate(zip(events,fixtures(),strict=True)):
        assert a==e['offsets'] and errors==e['errors']
        dev = Audit(e)
        ranks = dev.rounds()
        for j,m in enumerate(ARMS):
            exchanges = dev.inspect(e[m],m,weights[j],ranks)
            if m=='live':
                swaps = exchanges
            if m in ('live','neg'):
                weights[j] = e[m]['weights']
        assert weights[0]==weights[-1]
        necessary,chain = dev.chain(e['live']['log'],ranks)
        audit.append(dict(job=i+1,ranks=[ranks.get(x) for x in range(18)],
                          target_round=ranks.get(dev.t),necessary=necessary,chain=chain,swaps=swaps))
    for i in range(0,72,24):
        g = audit[i:i+24]
        print('rounds',Counter(a['target_round'] for a in g),
              'links',Counter(len(a['chain'])-1 for a in g))
        print('swaps',Counter(x[-1] for a in g for x in a['swaps']))
        print('longest',max((len(a['chain'])-1,a['job'],a['chain']) for a in g))
        print('blocked',[(a['job'],a['ranks'].count(None)) for a in g if not a['chain']])
        print('prices',[sum(e[m]['total'] for e in events[i:i+24]) for m in ARMS])
    raw = (json.dumps(audit,sort_keys=True,separators=(',',':'))+'\n').encode()
    path = ROOT/'ballast_audit.json'
    if mode=='record':
        with path.open('xb') as f:
            f.write(raw)
    assert path.read_bytes()==raw


if __name__=='__main__':
    main(sys.argv[1])
