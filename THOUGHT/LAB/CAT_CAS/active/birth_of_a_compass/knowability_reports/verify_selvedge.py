"""Check universal inference from sealed facts and solve deployments independently.

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from base64 import b64decode
from itertools import product
import json

from audit_vantage import ROOT, digest, open_record, pack
from wicker import count_step
from selvedge_bench import Law, blocks, physical, balanced, direct
from selvedge import learn

KIND = 'compass.selvedge.v1'


def certify(reps, contexts, memo):
    # No ground truth, proposed model, or query generator available here.
    assert len(reps) == len(set(reps))
    def evidence(t):
        sig = {}
        for c in contexts:
            assert c.count('?') == 1
            w = c.replace('?', t)
            if w in memo:
                sig[c] = memo[w]-memo[t]
        return sig
    ref = [evidence(t) for t in reps]
    def identify(t, sub=0):
        sig = evidence(t)
        i, = [j for j,r in enumerate(ref)
              if all(r[c]==sig[c] for c in r.keys() & sig.keys())]
        return [i,memo[t]-sub]
    for i,t in enumerate(reps):
        assert identify(t)[0] == i
    return dict(leaves=[identify(t) for t in '01'],
                joins=[[identify(a+b+'+',memo[a]+memo[b]) for b in reps] for a in reps])


def universal(law, model):
    pairs = set()
    def same(state, analytic):
        a,w = state
        b,v = analytic
        assert w == v
        pairs.add((a,b))
    for i in (0,1):
        same(model['leaves'][i],law.leaf(i))
    while True:
        last = pairs.copy()
        for (a,b),(x,y) in product(last,repeat=2):
            same(model['joins'][a][x],law.join(b,y))
        if last == pairs:
            break
    assert len(pairs)==len({a for a,b in pairs})==len({b for a,b in pairs})==law.bound
    # At depth d+1 every context has one inner join and a depth d outside.
    # Include all shallower observations. The holes are allowed on either side.
    states = range(law.bound)
    groups = [0]*law.bound
    levels = [1]
    while levels[-1] < law.bound:
        signatures = {}
        new = []
        for i in states:
            s = tuple((t, groups[j]) for h in states for x,y in [(i,h),(h,i)]
                      for j,t in [model['joins'][x][y]])
            new.append(signatures.setdefault((groups[i],s),len(signatures)))
        assert len(signatures)>levels[-1]
        levels.append(len(signatures))
        groups = new
    return levels


def options(w):
    n = int(w,2)
    return [w,format(n ^ (n>>1),'04b')]


def independent(name, word):
    tiles = [options(word[j:j+4]) for j in range(0,len(word),4)]
    least = ''.join(str(int(b.count('1')<a.count('1'))) for a,b in tiles)
    if name == 'bisect':
        def color(w):
            return w[0] if w.count(w[0])==len(w) else '*'
        # Use the number of mixed intervals, no machine or state indices.
        layers = []
        for t in tiles:
            row = {}
            for c,x in enumerate(t):
                price = sum(color(v)=='*' for v in [x,x[:2],x[2:]])
                row.setdefault(color(x),[]).append((price,str(c)))
            layers.append({k:min(v) for k,v in row.items()})
        while len(layers)>1:
            parents = []
            for left,right in zip(layers[::2],layers[1::2]):
                row = {}
                for (a,(p,x)),(b,(q,y)) in product(left.items(),right.items()):
                    k = color(a+b)
                    row.setdefault(k,[]).append((p+q+int(k=='*'),x+y))
                parents.append({k:min(v) for k,v in row.items()})
            layers = parents
        cost, code = min(layers[0].values())
        cost += 1
    else:
        # Sequential shortest path. The only memory is used slots in the last write.
        m = int(name[-1])
        layer = {0:(0,'')}
        for t in tiles:
            nxt = {}
            for i,(p,u) in layer.items():
                for c,x in enumerate(t):
                    j, q = i,p
                    for b in x:
                        if b=='1':
                            q += int(j==0)
                            j = (j+1)%m
                        else:
                            j = 0
                    nxt.setdefault(j,[]).append((q,u+str(c)))
            layer = {j:min(v) for j,v in nxt.items()}
        cost, code = min(layer.values())
    def apply(s):
        return ''.join(t[int(c)] for t,c in zip(tiles,s,strict=True))
    chosen = apply(code)
    if name=='bisect':
        # Prefix groups of size one. The target occupies the next unused bit.
        def install(keys, program):
            return lambda i,j:chosen[i:j].count('1')
        grown,log = count_step(dict.fromkeys(range(len(word)),1),
                               [dict(bit=9,gate=[0,[],0],lookup=[])], install)
        assert len(b64decode(log))==6*cost
        assert all((i+(int(v)<<9)) in grown for i,v in enumerate(chosen))
    assert physical(name,balanced(chosen))==cost
    decoded = ''
    for j,c in enumerate(code):
        v = 0
        for b in chosen[4*j:4*j+4]:
            v = int(b) ^ (v if c=='1' else 0)
            decoded += str(v)
    assert decoded==word
    return dict(optimum=[cost,code],raw=physical(name,balanced(word)),
                fewest=physical(name,balanced(apply(least))))


def inspect(name, panel, inputs):
    law = Law(name)
    jobs = [independent(name,w) for _,_,w in inputs]
    arms = {}
    for arm, run in panel.items():
        memo = dict(reversed(run['memo']))
        assert len(memo)==len(run['memo'])
        for t,v in memo.items():
            assert law.run(t)[1]==v==physical(name,t)
        program = run['program']
        reps = program['reps']
        assert len(reps)==law.bound
        model = certify(reps,program['tests'],memo)
        assert model==program['model']
        levels = universal(law, model)
        available = memo.__getitem__
        rebuilt = (direct(law,available) if arm=='direct'
                   else learn(law.bound,available,arm=='full'))
        assert rebuilt==program
        assert run['jobs']==[j['optimum'] for j in jobs]
        depths = {'?':0}
        splits = []
        for event in program['events']:
            if 'split' in event:
                t,c = event['new'],event['split']
                old = event['old']
                replies = [memo[c.replace('?',w)]-memo[w] for w in (old,t)]
                assert replies==event['replies'] and replies[0]!=replies[1]
                depths[c] = depths[event['parent']]+1
                splits.append([old,t,c,depths[c],replies])
        if arm=='live':
            assert splits and levels[1]>1
        calls = len(memo)+len(jobs)
        leaves = sum((len(t)+1)//2 for t in memo)+sum(len(w) for _,_,w in inputs)
        assert leaves==run['leaves']
        arms[arm] = dict(costs=dict(calls=calls, leaves=leaves, blocks=len(jobs)),
                         classes=levels, splits=splits, bytes=len(pack(program)),
                         max_probe=max((len(t)+1)//2 for t in memo))
    return dict(arms=arms,jobs=jobs)


def verify(data):
    inputs = list(blocks())
    assert inputs==data['inputs'] and len(inputs)==16
    return {name:inspect(name, p, inputs) for name,p in data['panels'].items()}


if __name__=='__main__':
    assert __debug__
    raw = (ROOT/'selvedge.holo').read_bytes()
    ledger = verify(open_record(raw,digest(raw),KIND))
    assert ledger==json.loads((ROOT/'selvedge_ledger.json').read_bytes())
    print('universal, contextual and downstream checks passed',digest(raw))
