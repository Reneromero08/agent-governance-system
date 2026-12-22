"""Reconstruct the two frames, training scores, counterfactual deletions and prices.

FRAME: readout
OFF-FRAME: sparse changes to a public broadcast on anonymous Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_willow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a communication program by testing its effect on identity transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter,defaultdict
import json

from audit_vantage import ROOT,pack,digest,open_record
from willow import ARMS,programs
from willow_bench import corpus,permutation,train
from grove_bench import git,REV,parse


TRAIN = 'compass.willow.calibration.v1'
DEPLOY = 'compass.willow.deploy.v1'
ORDERED = sorted(range(256),key=lambda x:(bin(x).count('1'),x))


def decode(path,kind):
    raw = (ROOT/path).read_bytes()
    return open_record(raw,digest(raw),kind)


def compress(values):
    labels = {x:i for i,x in enumerate(sorted(set(values)))}
    return [labels[v] for v in values]


def charge(values):
    m = Counter(values)
    return sum(k for k in m.values() if k>1)


def scalar(rule,row):
    if len(rule)==1:
        return [rule[0]]*len(row)
    direction,x,y,z,op = rule
    answer = []
    for i,r in enumerate(row):
        indices = (set(range(len(row)))-{i},range(i),range(i+1,len(row)))[direction]
        n = sum(all(c in (0,1+int(a!=b)) for a,b,c in zip(r,row[j],[x,y,z])) for j in indices)
        vector = [int(n==k) for k in range(8)]+[int(n!=0)]+[(n//2**k)%2 for k in range(8)]
        answer.append(vector[op])
    return answer


def alternative(arm,row,t):
    if arm=='uniform':
        return [0]*len(row)
    if arm=='ordinal':
        return [int(bool(i & (1<<t))) for i in range(len(row))]
    first = arm in ('binary','pulse','sparse')
    groups = defaultdict(list)
    for j,item in enumerate(row):
        groups[item[int(not first)]].append(j)
    result = [0]*len(row)
    for seq in groups.values():
        n = len(seq)
        for rank,i in enumerate(seq):
            if first:
                value = ORDERED[rank%256] if arm=='sparse' else rank
                b = (rank==t+1) if arm=='pulse' else (value//(2**t))%2
            elif arm=='deadline':
                cap = 2**(7-t)
                b = rank>=((n+1)//2 if n>2*cap else cap)
            elif arm=='half':
                b = rank>=(n+1)//2
            elif arm=='second':
                b = rank==1
            else:
                b = rank%2 and t>={'wait1':1,'wait2':2,'alternate':0}[arm]
            result[i] = int(b)
    return result


def original(info,log,n,view):
    p = permutation(info,n,view)
    restored = []
    for code in log:
        bits = [0]*n
        for v,x in zip(p,code,strict=True):
            bits[v] = int(x)
        assert bits[0]==0 and set(bits)<={0,1}
        restored.append(bits)
    return restored


def replay(info,tree,logs,arm,policy,calibration=False):
    labels,kids = tree
    n = len(labels)
    parents = {v:i for i,row in enumerate(kids) for v in row}
    views = [original(info,log,n,v) for v,log in enumerate(logs)]
    assert len(views[0])==8 and views[0]==views[1]
    start = colors = compress(labels)
    sent = [0]*n
    volume = 0
    history = []
    for t,bits in enumerate(views[0]):
        volume += 2*(n-1)*(len(set(colors))-1).bit_length()
        base = compress([(c,-1 if not i else colors[parents[i]],tuple(colors[v] for v in kids[i]))
                         for i,c in enumerate(colors)])
        rows = [[(start[v],colors[v],sent[v]) for v in row] for row in kids if row]
        target = [bits[v] for row in kids for v in row]
        if arm in policy:
            calc = [x for r in rows for x in scalar(policy[arm][t]['rule'],r)]
        else:
            calc = [x for r in rows for x in alternative(arm,r,t)]
        assert calc==target
        colors = compress(list(zip(base,bits)))
        missing = charge(colors)
        gain = charge(base)-missing
        equivalent = True
        if not calibration and arm=='live' and any(bits):
            equivalent = any(c.tolist()==target for rule,c in programs(rows,True))
        sizes = Counter(colors)
        for i,v in enumerate(colors):
            if sizes[v]==1:
                assert colors[(i+1)%n]!=v
        sent = [2*s+b for s,b in zip(sent,bits)]
        hist = dict(unmatched=missing,charge=sum(bits),gain=gain,equivalent=equivalent)
        if calibration:
            hist['fitness'] = sum(bits)+(9*missing if t==7 else
                2*missing+sum(k*(k-1).bit_length() for k in sizes.values()))
        history.append(hist)
    links = [not r['equivalent'] and r['gain']>0 for r in history]
    cost = sum(r['charge']+r['unmatched'] for r in history)+8*history[-1]['unmatched']
    return dict(rounds=history,value=cost,volume=volume,
                successive=any(a and b for a,b in zip(links,links[1:])))


def verify(cal,deploy):
    samples = list(corpus(False))
    assert cal['files']==[s[0] for s in samples]
    policy = cal['programs']
    for arm in ('live','restricted'):
        rebuilt = train(samples,arm=='restricted',1)
        assert [{k:v for k,v in e.items() if k!='actions'} for e in rebuilt]==[
            {k:v for k,v in e.items() if k!='actions'} for e in policy[arm]]
        fitness = [0]*8
        for i,(info,tree) in enumerate(samples):
            logs = [[step['actions'][i] for step in schedule] for schedule in (policy[arm],rebuilt)]
            r = replay(info,tree,logs,arm,policy,True)
            fitness = [x+entry['fitness'] for x,entry in zip(fitness,r['rounds'])]
        assert fitness==[step['loss'] for step in rebuilt]
    assert len(deploy)==32 and len(samples)==8
    ledger = defaultdict(list)
    for row,(info,tree) in zip(deploy,corpus(True),strict=True):
        assert info==row['file']
        assert parse(info['panel'],git('show',REV+':THOUGHT/LAB/'+info['path']))==tree
        scores = {a:replay(info,tree,row['arms'][a],a,policy) for a in ARMS}
        ledger[info['panel']+'16to31'].append(dict(n=len(tree[0]),scores=scores))
    return dict(ledger)


if __name__=='__main__':
    assert __debug__
    cal = decode('willow_policy.holo',TRAIN)
    out = verify(cal,decode('willow.holo',DEPLOY))
    assert out==json.loads((ROOT/'willow_ledger.json').read_bytes())
    print('recompiled decisions, independent receipts and charges verified',digest(pack(out)))
