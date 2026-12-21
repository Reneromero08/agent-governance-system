"""One catalogue builder with a persistent bank of observation contexts.

FRAME: readout
OFF-FRAME: complete prediction from anonymous machine checkpoints
CARRIER: catalytic_tape
REPRO: python3 -B audit_rivet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving the cost of certifying a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software services with a supplied checkpoint comparator
"""
from codecs import getincrementaldecoder
from collections import Counter
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from rivet import acquire
from rivet_check import verify,evaluate,receipts,prove,census
from audit_vantage import pack,digest,transition,envelope,open_record
from audit_graft import seal

KIND = 'compass.rivet.v1'


def decoder(name):
    factory = getincrementaldecoder(name)
    letters = bytes.fromhex('41 80 a0 d8 dc ed')
    def step(f,a):
        d = factory('strict')
        if f:
            if a[0] is None:
                return None
            d.setstate(a[0])
            try:
                d.decode(letters[f-1:f])
            except UnicodeDecodeError:
                return None
        return d.getstate()
    def lamp(s):
        if s is None:
            return 0
        d = factory('strict')
        d.setstate(s)
        try:
            d.decode(b'',True)
        except UnicodeDecodeError:
            return 0
        return 1
    return (0,)+(1,)*len(letters),step,lamp


def calendar(n,d,day,parity=False):
    def step(f,a):
        if f==0:
            return 1
        if f==1:
            return ((a[0]<<d)|(a[0]>>(n-d)))&((1<<n)-1)
        return a[0]^a[1] if parity else a[0]|a[1]
    def lamp(s):
        return int(day is not None and bool(s&(1<<day)))
    return (0,1,2),step,lamp


def cases():
    yield 'be',decoder('utf-16-be')
    yield 'sig',decoder('utf-8-sig')
    yield 'four',calendar(4,1,0)
    yield 'five',calendar(5,1,0)
    yield 'shift',calendar(5,2,2,True)
    yield 'dark',calendar(4,1,None)


def channel(sig,step,lamp):
    log = []
    costs = Counter()
    loan = bytearray([151])
    def read(*terms):
        states = [evaluate(sig,t,step) for t in terms]
        bit = lamp(states[0]) if len(states)==1 else int(states[0]==states[1])
        loan[0] ^= bit
        result = loan[0]^151
        loan[0] ^= bit
        assert loan[0]==151
        log.append([t.hex() for t in terms]+[result])
        costs['nodes'] += sum(map(len,terms))
        costs['calls'] += 1
        costs['bits' if len(states)==1 else 'yes' if result else 'no'] += 1
        assert costs['calls']<=100000 and costs['nodes']<=8000000
        return result
    return read,log,costs


def depths(trace,model,history):
    edges = {(f,tuple(args)):z for f,args,z in model['table']}
    stats = Counter()
    n = 0
    for f,args,target,_,tests in trace:
        remaining = [i for i in range(n) if history[0][target]==history[0][i]]
        for program,bit,removed,legacy in tests:
            def result(i):
                for op,side,j in program:
                    a = (i,) if j<0 else (i,j) if side==0 else (j,i)
                    i = edges[op,a]
                return history[0][i]
            assert result(target)==bit
            stats['tests'] += 1
            stats['eliminated'] += removed
            stats['reused'] += int(legacy)
            d = len(program)
            stats['max_depth'] = max(stats['max_depth'],d)
            # Is any currently available pair separated by this test
            # impossible to distinguish at a smaller intrinsic depth?
            if d<len(history) and any(history[d-1][a]==history[d-1][b]
                                      and result(a)!=result(b)
                                      for a in remaining for b in remaining if a<b):
                stats['tight_depth'] = max(stats['tight_depth'],d)
            remaining = [a for a in remaining if result(a)==bit]
        n = max(n,target+1)
    return dict(stats)


def run(record):
    cpu = Counter()
    started = process_time()
    counts = census()
    cpu['census'] = process_time()-started
    print('term census',counts,flush=True)
    rows = []
    memory = {}
    for name,(sig,step,lamp) in cases():
        identity = ''.join(map(str,sig))
        arms = {}
        for mode in ('live','direct','one','cold'):
            started = process_time()
            read,log,cost = channel(sig,step,lamp)
            bank = memory.get(identity,[])
            model,selected,trace,hits = acquire(sig,read,read,bank,mode)
            cpu[mode] += process_time()-started
            started = process_time()
            payload = dict(model=model,programs=selected,signature=sig)
            packet = envelope(KIND,payload,[transition({},payload,'induce_catalogue',0)],
                              'evaluate arbitrary finite expressions')
            pin = digest(packet)
            decoded = open_record(packet,pin,KIND)
            assert pack(decoded)==pack(payload)
            cpu['packets'] += process_time()-started
            started = process_time()
            checked = decoded['model']
            stages,history = verify(checked,sig,step,lamp)
            n = len(checked['labels'])
            lower = sum(n**k for k in sig)-n
            assert cost['yes']==lower
            info = depths(trace,model,history)
            stats = dict(n=n,floor=lower,cost=dict(cost),hits=hits,stages=stages,
                         instruments=info,packet=len(packet),pin=pin)
            arms[mode] = dict(stats=stats,log=log,trace=trace)
            if mode=='live':
                memory[identity] = decoded['programs']
                live = checked
                archive = packet
                nodes,labels,yes,no = receipts(sig,log)
                assert prove(sig,nodes,labels,yes,no,n) is None
                assert prove(sig,nodes,labels,yes+[yes[0]],no,n) is None
                if name=='four':
                    arms[mode]['deletions'] = [prove(sig,nodes,labels,yes[:i]+yes[i+1:],no,None)
                                               for i in range(len(yes))]
                    assert all(arms[mode]['deletions'])
                arms[mode]['model'] = live
            else:
                assert checked==live
            cpu['audit'] += process_time()-started
        rows.append(dict(name=name,arms=arms))
        print(name,arms['live']['stats'],[a['stats']['cost']['calls'] for a in arms.values()],flush=True)
    started = process_time()
    seal('rivet.holo',archive,record)
    seal('rivet_stream.json',pack(dict(rows=rows,census=counts,memory=memory))+b'\n',record)
    cpu['archive'] = process_time()-started
    print('cpu',dict(cpu),'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
