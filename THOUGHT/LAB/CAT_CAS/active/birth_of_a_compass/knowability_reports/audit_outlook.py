"""Buy anonymous text edits, score immutable targets and isolate transferred programs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_outlook.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing delayed credit for self-generated string programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline tasks on real file names, no hardware claim
"""
import json
from pathlib import PurePosixPath
from random import Random
import re
import resource
import subprocess
import sys
from time import perf_counter, process_time

from outlook import (Reader, ROOT, LIMIT, ARMS, pack, digest, transition, seal, reopen)

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/006.plan.json'
PACKET = ROOT/'outlook.holo'
LEDGER = ROOT/'outlook_stream.jsonl'
PAIRS = ROOT/'outlook_pairs.json'
REV = 'c3f96122cef0e4b1b864d30f08d9f3e12fae5b24'
OPS = [lambda s:s.rsplit('/',1)[-1],lambda s:s.rpartition('/')[0],
       lambda s:s[:s.rindex('.')] if '.' in s.rsplit('/',1)[-1] else s,
       str.upper,str.lower,str.title,lambda s:s.replace('_',' '),lambda s:s.replace('_','-'),
       lambda s:s.replace('/','.'),lambda s:s.replace('-','_')]
Random(921905).shuffle(OPS)


def request(s, k):
    p = PurePosixPath(s)
    directory = p.parent.name
    module = '.'.join(p.with_suffix('').parts)
    return (p.stem.replace('_',' ').title(),directory.replace('_','-').upper(),
            module.lower(),directory.replace('_',' ').lower(),
            p.stem.replace('_','-').upper(),directory.replace('_',' ').title(),
            module.upper(),p.stem.replace('_',' ').lower())[k]


def jobs():
    lines = subprocess.check_output(['git','ls-tree','-r','--name-only',REV,'--','.'],
                                    cwd=ROOT.parent).decode().splitlines()
    train, test = [], []
    for i, ext in enumerate(['py','md','lean']):
        choices = sorted(s for s in lines if 10<=len(s)<=125 and '/' in s
                         and '_' in s.split('/')[-2]
                         and re.fullmatch(r'[a-zA-Z0-9_/-]+\.'+ext,s))
        assert len(choices)>=128
        Random(921901+i).shuffle(choices)
        for j,s in enumerate(choices[:128]):
            k = j%4 + 4*(i==2 and j>=64)
            (train if j<64 else test).append((s,request(s,k)))
    Random(921904).shuffle(train)
    assert len(set(s for s,_ in train+test))==384
    return train,test


def execute(agent, i, task, train, **opts):
    start, target = task
    tape = bytearray(range(128))
    before = digest(tape)
    log = []
    def probe(s,a):
        data = s.encode()
        assert len(data)<=125
        for k,v in enumerate(data):
            tape[k] ^= v
        text = bytes(tape[k]^k for k in range(len(data))).decode()
        out = OPS[a](text)
        for k,v in enumerate(data):
            tape[k] ^= v
        assert digest(tape)==before and text==s
        log.append((s,a,out))
        return out

    rec = agent.search(i,start,target,probe,train,**opts)
    assert len(log)==rec['calls']<=LIMIT
    assert len(set((s,a) for s,a,_ in log))==len(log)
    # Check the search's reachability claims from the transcript alone.
    states = [start]
    assert len(log)==len(rec['actions'])
    for (s,a,t),(u,b,v) in zip(log,rec['actions']):
        assert states[u]==s and a==b and OPS[a](s)==t
        if v==len(states):
            assert rec['parents'][v]==u
            states.append(t)
        assert states[v]==t
    assert len(states)==rec['nodes']
    for j,c in zip(rec['expanded'],rec['credit']):
        w = rec['witness'][j]
        assert rec['similarity'][w]-rec['similarity'][j]==c>=0
        while w!=j:
            assert w>j
            w=rec['parents'][w]
    assert (target in states)==rec['hit']
    out = start
    for a in rec['path']:
        out = probe(out,a)
    assert (out==target)==rec['hit'] and len(rec['path'])<=LIMIT
    if rec['stored']:
        lookup = {(s,a):t for s,a,t in log}
        x = start
        for a in rec['stored']['word']:
            x = lookup[x,a]
        assert x in states
    rec.update(source=start,target=target,trace=digest(pack(log)),index=i,
               execution=len(rec['path']), entries=len(agent.book),
               restored=sum(len(s) for s,a,t in log))
    return rec


def cost(r):
    return r['calls']+r['execution']


def interventions(train, snapshots, receipts):
    carried = {}
    count = 0
    for j,actual in enumerate(receipts):
        i = actual['prior']
        e = actual['stored']
        if i is None or e is None:
            continue
        word = receipts[i]['stored']['word']
        if len(e['word'])<=len(word) or e['word'][:len(word)]!=word:
            continue
        probes = [((i,),None)] + carried.get(i,[])
        for path, alt in probes:
            if count>=512:
                yield dict(truncated=True)
                return
            rival = Reader('live',snapshots[j])
            edits = dict(mask=i) if alt is None else dict(replace=alt)
            b = execute(rival,j,train[j],True,**edits)
            assert b['stored']
            diff = actual['trace']!=b['trace'] and actual['actions']!=b['actions']
            survive = (diff and b['stored']['word']!=e['word'] and actual['hit']
                       and (not b['hit'] or cost(b)>cost(actual)))
            if survive:
                carried.setdefault(j,[]).append((path+(j,), b['stored']))
            b.update(line=path+(j,),survive=survive)
            count += 1
            yield b


def cold(pin):
    raw = PACKET.read_bytes()
    broken = json.loads(raw)
    broken['geometry']['coordinates']['rhs'][0]+=1
    try:
        reopen(pack(broken),digest(pack(broken)))
    except ValueError:
        pass
    else:
        raise AssertionError('mutated packet accepted')
    agent = reopen(raw,pin)
    before = agent.export()
    records = [digest(pack(execute(agent,i,t,False))) for i,t in enumerate(jobs()[1])]
    assert before==agent.export()
    print(json.dumps(records))


def write(path, payload, record):
    if record:
        with path.open('xb') as f:
            f.write(payload)
    assert payload==path.read_bytes()
    print(path.name, digest(payload))


def run(record):
    assert __debug__
    wall,cpu = perf_counter(),process_time()
    train,test = jobs()
    plan = PLAN.read_bytes()
    ledger, held, seen = [], {}, {}
    for arm in ARMS:
        agent = Reader(arm)
        history, snapshots, receipts = [], [], []
        t,c = perf_counter(),process_time()
        for i,job in enumerate(train):
            state = agent.export()
            if arm=='live':
                snapshots.append(state)
            row = execute(agent,i,job,True)
            receipts.append(row)
            history.append(transition(state,agent.export(),'paid search '+str(i),i))
        seen[arm] = receipts
        for r in receipts:
            ledger.append(dict(arm=arm,stage='learn',**r))
        if arm=='live':
            raw = seal(agent,history)
            write(PACKET,raw,record)
            pin = digest(raw)
            assert agent.export()==reopen(raw,pin).export()
            extra = list(interventions(train,snapshots,receipts))
            ledger.extend(dict(arm=arm,stage='ablate',**r) for r in extra)
            print('interventions',len(extra),[r['line'] for r in extra if r.get('survive')][:10])
        state = agent.export()
        held[arm] = [execute(agent,i,job,False) for i,job in enumerate(test)]
        assert state==agent.export()
        for r in held[arm]:
            ledger.append(dict(arm=arm,stage='held',**r))
        print(arm,'learn',sum(r['hit'] for r in receipts),
              'held',[sum(r['hit'] for r in held[arm][i:i+64]) for i in range(0,192,64)],
              'wall CPU',round(perf_counter()-t,3),round(process_time()-c,3))
    child = subprocess.check_output([sys.executable,'-B',__file__,'cold',pin],cwd=ROOT)
    fresh = json.loads(child)
    assert len(fresh)==192
    rows = {}
    for k,name in enumerate(json.loads(plan)['holdouts']):
        sl = slice(64*k,64*k+64)
        def arm(a):
            data = seen[a]+held[a][sl]
            return dict(value=sum(r['hit'] for r in held[a][sl]),
                        costs={key:max(r[field] for r in data) for key,field in
                               [('max paid calls','calls'),('max execution','execution'),
                                ('memory entries','entries')]})
        best = max((arm(a) for a in ARMS if a not in ('live','rotate')),key=lambda r:r['value'])
        noise = sum(digest(pack(r))!=h for r,h in zip(held['live'][sl],fresh[sl]))
        rows[name] = dict(candidate=arm('live'),baseline=best,uncertainty=0,noise=noise,
                          valid=noise==0,signal=max(0,arm('live')['value']-arm('rotate')['value']))
    write(LEDGER,b''.join(pack(r)+b'\n' for r in ledger),record)
    write(PAIRS,pack(dict(plan_sha256=digest(plan),trials=['one-outlook-stream'],rows=rows))+b'\n',record)
    print('wall CPU',perf_counter()-wall,process_time()-cpu,'peak KiB',
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cold CPU',
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime)


if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='cold':
        cold(sys.argv[2])
    else:
        assert sys.argv[1] in ('check','record')
        run(sys.argv[1]=='record')
