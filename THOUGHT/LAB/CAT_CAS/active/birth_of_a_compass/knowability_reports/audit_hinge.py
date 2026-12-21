"""Calibration and uniform repair across the full four-port installation census.

FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B audit_hinge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from itertools import combinations
import json
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from hinge import Planner,worlds,derive,shape,Compiler
from hinge_check import verify_rules,breaches,bank,adaptive,inspect,impossible

PIN = 'd9d9d1d48ffec5e0452a8119fbd40e2c27740fe28c42ad59f34cfc494d0d4389'
KIND = 'compass.hinge.v1'
MODES = ('identity','language','uniform')


def meter(f):
    tape = bytearray([177])
    def read(j):
        tape[0] ^= f>>j&1
        out = tape[0]^177
        tape[0] ^= f>>j&1
        assert tape[0]==177
        return out
    return read


def jobs():
    rng = Random(1004101)
    rows = [x for x in range(64) if x.bit_count()==3]
    for _ in range(12):
        yield rows,6,sum(rng.getrandbits(1)<<i for i in range(len(rows)))
    yield [1<<i for i in range(64)],64,(1<<64)-1


def challenges(planner):
    # A table where a row is the desired column and all *other*
    # columns are raw sensors isolates any disagreement in the grammar.
    examples = []
    for a,b in combinations(planner.groups,2):
        p,q = next((p,q) for p,q in a+b if
                   any(i<=p and j<=q for i,j in a)!=any(i<=p and j<=q for i,j in b))
        y = (1<<p)-1
        wires = [v for v in range(1<<(p+q)) if v!=y]
        rows = [sum((v>>k&1)<<i for i,v in enumerate(wires)) for k in range(p+q)]
        results = []
        for key in (a,b):
            mask = planner.groups[key]
            f = planner.tables[(mask&-mask).bit_length()-1]
            c = Compiler(derive(f,f),rows,len(wires),Counter())
            z,d = c.build(c.domain,y)
            if d:
                impossible(f,rows,len(wires),y,d)
            else:
                inspect(f,rows,len(wires),y,list(c.wires),[z])
            results.append([f,d])
        assert bool(results[0][1])!=bool(results[1][1])
        examples.append([p,q,results])
    return examples


def chains(planner):
    # Check every sibling continuation, not just the next selected query.
    events = Counter()
    longest = []
    def visit(s):
        nonlocal longest
        _,_,j = planner.best(s,'uniform')
        if j is None:
            return set(),[]
        outcomes = [visit(s&~planner.columns[j]),visit(s&planner.columns[j])]
        all_nodes = {j}
        path = [j]
        for i,(nodes,child) in enumerate(outcomes):
            all_nodes.update(nodes)
            if child:
                events['adjacent'] += 1
                if child[:1] != outcomes[1-i][1][:1]:
                    events['changed'] += 1
                if child[0] not in outcomes[1-i][0]:
                    events['absent'] += 1
                    path = max(path,[j]+child,key=len)
        longest = max(longest,path,key=len)
        return all_nodes,path
    visit(planner.start)
    return dict(events=events,path=longest)


def run(mode):
    assert __debug__ and mode in ('record','check')
    record = mode=='record'
    cpu = Counter()
    start = process_time()
    old = open_record((ROOT/'clasp.holo').read_bytes(),PIN,'compass.clasp.v1')
    initial = sum(b<<i for i,b in enumerate(old['table']))
    prior = derive(initial,initial)
    tables = worlds()
    assert len(tables)==len(set(tables))==166 and initial in tables
    planner = Planner(tables)
    costs = {m:planner.best(planner.start,m) for m in MODES}
    assert len({s for s,_ in planner.cache})<=10000
    cpu['plan'] += process_time()-start
    print('DP',len(planner.cache),costs,'classes',len(planner.groups),flush=True)
    start = process_time()
    leaves,logs,loose,dist = {},{m:[] for m in MODES},{},{}
    for m in MODES:
        lengths = Counter()
        for i,f in enumerate(tables):
            s,log = planner.calibrate(meter(f),m)
            assert s>>i&1
            logs[m].append(log)
            lengths[len(log)] += 1
            lo,hi = planner.interval(s)
            if m=='language' and not planner.ready(s,'uniform'):
                loose[str(s)] = [lo,hi,shape(derive(lo,lo)),shape(derive(lo,hi))]
            if m=='uniform':
                leaves[str(s)] = dict(interval=[lo,hi],rules=derive(lo,hi))
        assert (max(lengths),sum(k*v for k,v in lengths.items()))==costs[m][:2]
        dist[m] = dict(lengths)
    cpu['calibrate'] += process_time()-start
    start = process_time()
    coord = dict(prior=prior,leaves=leaves)
    raw = envelope(KIND,coord,[transition(prior,coord,'induce',0)],'construct or separate')
    pin = digest(raw)
    leaves = open_record(raw,pin,KIND)['leaves']
    cpu['archive'] += process_time()-start
    start = process_time()
    rev = [int(format(x,'04b')[::-1],2) for x in range(16)]
    for f in tables:
        other = sum((f>>j&1)<<i for i,j in enumerate(rev))
        assert other in tables and shape(derive(f,f))==shape(derive(other,other))
        verify_rules(f,f,derive(f,f))
    # Odd parity preserves unanimity but not monotonicity. On complementary
    # input rows it cannot produce two ones, despite the apparent cover.
    odd = sum(((x&7).bit_count()%2)<<x for x in range(16))
    assert breaches(odd,odd,2,0) and all((odd>>x&1)!=(odd>>(15-x)&1) for x in range(16))
    examples = challenges(planner)
    links = chains(planner)
    cpu['laws'] += process_time()-start
    print('regions',len(leaves),'loose',len(loose),'depths',dist,'links',links,flush=True)
    samples = list(jobs())
    receipts = {}
    work,pay = Counter(),Counter()
    for label,lib in leaves.items():
        start = process_time()
        lo,hi = lib['interval']
        candidates = [f for i,f in enumerate(tables) if int(label)>>i&1]
        assert candidates == [f for f in tables if f&lo==lo and f&hi==f]
        assert lo in candidates and hi in candidates
        verify_rules(lo,hi,lib['rules'])
        for f in candidates:
            verify_rules(f,f,lib['rules'])
        cpu['laws'] += process_time()-start
        small,large = [],[]
        start = process_time()
        for y in range(64):
            c = Compiler(lib['rules'],list(range(1,7)),3,work)
            depth,tree = c.decision(y)
            small.append([depth,tree,list(c.wires)])
        for rows,n,y in samples:
            c = Compiler(lib['rules'],rows,n,work)
            z,obstruction = c.build(c.domain,y)
            large.append([z,obstruction,list(c.wires)])
        cpu['construct'] += process_time()-start
        start = process_time()
        for f in candidates:
            for y,(d,t,w) in enumerate(small):
                assert adaptive(bank(f),63,y)==d
                gates,bits,real = inspect(f,list(range(1,7)),3,y,w,t)
                assert real==d
                pay['gate_calls'] += gates
                pay['mode_bits'] += bits
                pay['depth'+str(d)] += 1
            for (rows,n,y),(z,bad,w) in zip(samples,large,strict=True):
                if bad:
                    impossible(f,rows,n,y,bad)
                    pay['blocked'] += 1
                else:
                    pay['large_calls'] += inspect(f,rows,n,y,w,[z])[0]
                    pay['constructed'] += 1
        cpu['verify'] += process_time()-start
        receipts[label] = dict(small=small,large=large)
    start = process_time()
    data = dict(pin=pin,jobs=receipts,worlds=tables,prices=costs,logs=logs,loose=loose,
                work=work,pay=pay,links=links,transfer=samples,challenges=examples)
    seal('hinge.holo',raw,record)
    seal('hinge_cases.json',pack(data)+b'\n',record)
    cpu['seal'] += process_time()-start
    print(dict(work),dict(pay),dict(cpu),getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    run(sys.argv[1])
