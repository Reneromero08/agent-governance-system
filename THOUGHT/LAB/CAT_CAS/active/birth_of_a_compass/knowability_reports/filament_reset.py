"""An exact adversary allowed to redesign the whole three-layer instrument.

FRAME: readout
OFF-FRAME: retrospective measurement bounds on anonymous binary records
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B filament_reset.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test whether aggregate discoveries survive every shallower experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference on fixed training trajectories
"""
from fractions import Fraction as F
from functools import cache
from itertools import product
import json
import sys
from time import monotonic,process_time

from audit_latticework import ROOT,KIND,open_record,digest,pack,seal,archive,np
from latticework_proof import PACKET

PIN = '73d3b7e3161685a996458e14a474ca577f804205f2152000618a9df482aafd88'


def inputs():
    raw = (ROOT/'filament_receipt.json').read_bytes()
    assert digest(raw)==PIN
    data = json.loads(raw)
    for name,pin in data['pins'].items():
        assert digest((ROOT/name).read_bytes())==pin
    key = 'latticework-lean'
    hit, = [(k,i,r) for k in ('latticework-python',key)
            for i,p in enumerate(data[k]) for r in p['archived'] if r['result']['strict']]
    assert hit[:2]==(key,9) and hit[2]['t']==2
    saved = open_record((ROOT/'latticework.holo').read_bytes(),PACKET,KIND)[key][9]
    entry = json.loads((ROOT/'latticework_ledger.json').read_bytes())[key][9]
    link, = [a for a in entry['proof']['links'] if a['read']==2]
    seen = set()
    archive('EIGEN_HOLO','.py',seen)
    paths,blobs = archive('CAT_CAS','.lean',seen)[9]
    assert paths==saved['files']
    words = [(int.from_bytes(b,'little')>>(t*17))&131071
             for b in blobs[:4] for t in range(1927)]
    x = np.array([[w>>j&1 for j in range(16)] for w in words])
    y = np.array([w>>16 for w in words])
    z = y.copy()
    for a,b,c,d in link['switch']:
        assert y[[a,b,c,d]].tolist()==[0,1,1,0]
        z[[a,b,c,d]] = [1,0,0,1]
    assert (z!=y).sum()==96
    return x,(y,z),saved['arms']['live']['program']['layers'][:3],link['alternate'],hit[2]['result']


def follow(x,layers):
    s = [0]*len(x)
    for layer in layers:
        s = [layer[a][1+row[layer[a][0]]] for a,row in zip(s,x,strict=True)]
    return np.array(s)


def sse(n,p,q):
    return p*(1-q)**2+(n-p)*q**2


def direct(x,banks,layers,alternate,reference):
    incoming = follow(x,layers[:2])
    observed = []
    for last,y in zip((layers[2],alternate),banks,strict=True):
        s = follow(x,layers[:2]+[last])
        predictions = np.zeros(len(x),dtype=int)
        for k in set(s):
            n,p = int((s==k).sum()),int(y[s==k].sum())
            predictions[s==k] = round(F(4096*(p+1),n+2))
        observed.append(F(int(((4096*y-predictions)**2).sum()),4096**2))
    assert list(map(str,observed))==reference['informed']
    assert set(incoming)==set(range(4))
    table = []
    for a in range(4):
        costs = []
        for j in range(16):
            pair = []
            for y in banks:
                value = F(0)
                for b in range(2):
                    sub = y[(incoming==a)&(x[:,j]==b)]
                    n,p = len(sub),int(sub.sum())
                    value += F(p*(n-p),n or 1)
                pair.append(value)
            costs.append(pair)
        table.append(costs)
    floor,choice = min((sum(sum(row[j]) for row,j in zip(table,js,strict=True)),js)
                       for js in product(range(16),repeat=4))
    assert str(floor)==reference['blind'] and floor>sum(observed)
    return observed,dict(choices=list(choice),loss=str(floor),count=16**4)


def search(x,banks,observed):
    # Each conjunction has a single sufficient statistic per bank.
    @cache
    def counts(mask,ones):
        take = (words&mask)==ones
        return int(take.sum()),[int(y[take].sum()) for y in banks]
    words = x@(1<<np.arange(16))

    def solve(rule):
        use = [0] if rule=='first' else [1] if rule=='second' else [0,1]
        @cache
        def visit(mask,ones):
            if mask.bit_count()==3:
                n,p = counts(mask,ones)
                q = [F(o,n or 1) for o in p]
                if rule in ('common','grid'):
                    mean = F(sum(p),2*n or 1)
                    if rule=='grid':
                        mean = F(round(mean*4096),4096)
                    q = [mean,mean]
                return sum(sse(n,p[i],q[i]) for i in use),list(map(str,q))
            choices = []
            for j in range(16):
                bit = 1<<j
                if mask&bit:
                    continue
                left,l = visit(mask|bit,ones)
                right,r = visit(mask|bit,ones|bit)
                choices.append((left+right,j,l,r))
            cost,j,l,r = min(choices)
            return cost,[j,l,r]
        total,tree = visit(0,0)
        # Independent execution on all rows with exact probabilities.
        def leaf(w):
            branch = tree
            for _ in range(3):
                branch = branch[1+int(w[branch[0]])]
            return tuple(branch)
        values = [leaf(w) for w in x]
        losses = []
        for i in use:
            @cache
            def error(q,y):
                return (F(q)-y)**2
            losses.append(sum(error(q[i],int(y)) for q,y in zip(values,banks[i],strict=True)))
        assert sum(losses)==total
        if rule in ('common','grid'):
            assert all(u==v for u,v in values)
        return dict(tree=tree,states=visit.cache_info().currsize,total=str(total),
                    losses=list(map(str,losses)),dominates=all(a<=observed[i] for a,i in zip(losses,use)))
    results = {key:solve(key) for key in ('first','second','refit','common','grid')}
    return results


def main(mode):
    assert mode in ('check','record') and __debug__
    start = monotonic()
    assert digest((ROOT/'FILAMENT_RESET.md').read_bytes())=='a57f1162ee157fe4adbc8553c9fa6859a4cd2a02659b5f2fd8b309eccba8eab6'
    x,banks,layers,other,reference = inputs()
    actual,fixed = direct(x,banks,layers,other,reference)
    results = search(x,banks,actual)
    val = {key:F(v['total']) for key,v in results.items()}
    assert val['first']+val['second']<=val['refit']<=val['common']<=val['grid']
    print('observed',list(map(float,actual)),'fixed',fixed,'best independent',float(val['first']+val['second']))
    for k,v in results.items():
        print(k, float(val[k]),list(map(lambda u:float(F(u)),v['losses'])),v['dominates'],v['states'])
    data = dict(pin=PIN,actual=list(map(str,actual)),fixed=fixed,reset=results)
    seal('filament_reset.json',pack(data)+b'\n',mode=='record')
    print('wall',monotonic()-start,'process CPU',process_time())


if __name__=='__main__':
    main(sys.argv[1])
