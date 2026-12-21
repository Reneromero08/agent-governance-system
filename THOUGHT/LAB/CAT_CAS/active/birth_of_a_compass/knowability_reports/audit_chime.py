"""One shuffled stream, fresh replanning, retrospective pooling and interventions.

FRAME: readout
OFF-FRAME: exact recovery of joint populations from anonymous counters
CARRIER: catalytic_tape
REPRO: python3 -B audit_chime.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating higher order measurements from shared constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software observations, no hardware claim
"""
from collections import Counter,defaultdict
from itertools import combinations
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import pack,digest,transition,envelope,open_record
from audit_graft import seal
from chime import infer,possible,report
from chime_check import small,universal,CounterWire,certify

KIND = 'compass.chime.v1'


def cases():
    rng = Random(311221)
    gates = list(range(16))
    rng.shuffle(gates)
    stream = []
    for i,f in enumerate(gates):
        def add(label,d,rows):
            stream.append((str(i),f,label,d,rows))
        for d in (5,19):
            add('copy'+str(d),d,[0]*8+[(1<<d)-1]*8)
        x = rng.getrandbits(11)
        add('complement',11,[x]*8+[x^2047]*8)
        add('sparse',40,[x for m in range(1,9) for x in [rng.getrandbits(40)] for _ in range(m)])
        add('even',6,[i for i in range(64) if i.bit_count()%2==0])
    rng.shuffle(stream)
    return stream


def pooled(indices,pages):
    shared = set(range(16))
    for i in indices:
        shared &= possible(pages[i]['cold'])
    return shared


def decide(page,survivors):
    return len(report(page,survivors))==1


def minimum(target,old,pages):
    cold = pages[target]['cold']
    for k in range(len(old)+1):
        hits = [list(js) for js in combinations(old,k)
                if decide(cold,pooled([target,*js],pages))]
        if hits:
            return hits
    return []


def audit(pages):
    families = defaultdict(list)
    counts = Counter()
    totals = defaultdict(Counter)
    for j,r in enumerate(pages):
        cold,live,oracle = r['cold'],r['live'],r['oracle']
        prior = families[r['handle']]
        whole = pooled(prior+[j],pages)
        assert possible(live)==whole and possible(oracle)=={r['gate']}
        certified = decide(live,whole)
        assert certified==decide(cold,whole)
        counts['live'] += certified
        counts['cold'] += decide(cold,possible(cold))
        counts['oracle'] += decide(oracle,possible(oracle))
        counts['changed'] += live['log']!=cold['log']
        r['supports'] = minimum(j,prior,pages)
        assert certified==bool(r['supports'])
        for name in ('live','cold','oracle'):
            totals[name].update(r[name]['cost'])
        prior.append(j)
    for ids in families.values():
        common = pooled(ids,pages)
        assert common==pooled(reversed(ids),pages)
        for j in ids:
            r = pages[j]
            r['final'] = report(r['cold'],common)
            r['all_supports'] = minimum(j,[i for i in ids if i!=j],pages)
            counts['pooled'] += len(r['final'])==1
            counts['reversed'] += decide(r['cold'],pooled(ids[ids.index(j):],pages))
    conflict = next((i,j) for i,j in combinations(range(len(pages)),2)
                    if not pooled([i,j],pages))
    print('counts',dict(counts),'conflict',conflict,'costs',dict(totals),flush=True)
    return dict(counts=counts,conflict=conflict,totals=dict(totals))


def run(record):
    cpu = Counter()
    start = process_time()
    census = small()
    bound = universal()
    stream = cases()
    print('census',census,'null witnesses',bound,flush=True)
    cpu['census'] = process_time()-start
    memory = {}
    history = []
    pages = []
    for i,(key,f,kind,d,rows) in enumerate(stream):
        page = dict(handle=key,gate=f,kind=kind,width=d,population=rows)
        for name,prior in (('live',memory.get(key,list(range(16)))),
                           ('cold',range(16)),('oracle',[f])):
            start = process_time()
            meter = CounterWire(rows,d,f)
            result = infer(len(rows),d,prior,meter.read)
            result['cost'] = dict(calls=meter.calls,wire=meter.bits,nodes=meter.work)
            page[name] = result
            cpu[name] += process_time()-start
            start = process_time()
            certify(result,f,rows,d)
            if name=='oracle':
                for model in result['models'].values():
                    steps = model['steps']
                    if steps:
                        assert sum(a for a,_,_ in steps)==meter.calls
            cpu['check'] += process_time()-start
        start = process_time()
        current = memory | {key:sorted(possible(page['live']))}
        history.append(transition(memory,current,'keep_possible_buttons',i))
        packet = envelope(KIND,current,history,'infer hidden joint counts')
        page.update(pin=digest(packet),size=len(packet))
        memory = open_record(packet,page['pin'],KIND)
        assert current==memory
        pages.append(page)
        cpu['packet'] += process_time()-start
    start = process_time()
    summary = audit(pages)
    cpu['pool'] = process_time()-start
    start = process_time()
    seal('chime.holo',packet,record)
    seal('chime_stream.json',pack(dict(summary=summary,pages=pages,census=census,
                                      null=bound))+b'\n',record)
    cpu['archive'] = process_time()-start
    print('cpu',dict(cpu),'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
