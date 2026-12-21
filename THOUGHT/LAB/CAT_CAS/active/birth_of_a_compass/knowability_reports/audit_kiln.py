"""Meter blind recipes, certify entire catalogues and erase generalizations.

FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim
"""
from collections import Counter
import json
from random import Random
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from kiln import learn

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/013.plan.json'
KIND = 'compass.kiln.v1'
MODES = ('live','cold','local','first','neg')


def fixtures():
    gates = [t for t in range(16) if all(any(((t>>i)^(t>>(i^k)))&1
                                               for i in range(4)) for k in (1,2))]
    for d,first in enumerate((995101,995201,995301),4):
        wiring = Random(first-1)
        left,right = list(range(d)),list(range(d))
        wiring.shuffle(left)
        wiring.shuffle(right)
        for off in range(8):
            if off in (2,4,6):
                i,j = wiring.sample(range(d),2)
                right[i],right[j] = right[j],right[i]
            rng = Random(first+off)
            rule = list(zip(left,right,[rng.choice(gates) for _ in range(d)]))
            stock = rng.sample(range(1<<d),3)
            yield first+off,d,stock,rule


def evaluate(rule,x,y):
    return sum(((t>>(((x>>a)&1)+2*((y>>b)&1)))&1)<<i
               for i,(a,b,t) in enumerate(rule))


class Cap(Exception):
    pass


class Service:
    def __init__(self,stock,rule,flip):
        self.stock,self.rule,self.flip = stock,rule,flip
        self.readings = self.calls = 0
        self.loan = bytearray([97,164])
        self.pin = digest(self.loan)
        self.reset()

    def reset(self):
        self.items = self.stock.copy()
        self.log = []

    def mix(self,i,j,read):
        if self.calls>=512 or (read and self.readings>=256):
            raise Cap()
        self.calls += 1
        self.readings += int(read)
        a,b = self.items[i],self.items[j]
        y = evaluate(self.rule,a^self.flip,b^self.flip)^self.flip
        prior = self.loan[1]
        self.loan[1] ^= y
        self.items.append(prior^self.loan[1])
        self.loan[1] ^= y
        assert digest(self.loan)==self.pin
        self.log.append([a,b,y,int(read)])
        return len(self.items)-1,y if read else None


def run(case,mode,prior,erase=-1):
    _,d,raw,rule = case
    flip = (1<<d)-1 if mode=='neg' else 0
    stock = [x^flip for x in raw]
    meter = Service(stock,rule,flip)
    try:
        answer,carry = learn(d,stock,meter.mix,'live' if mode=='neg' else mode,prior,erase)
        assert answer['trace']==meter.log
        meter.reset()
        for a,b,y in answer['program']:
            meter.mix(meter.items.index(a),meter.items.index(b),False)
            assert y==meter.items[-1]
        assert len(set(meter.items))==len(meter.items)
        actual = [[evaluate(rule,x^flip,y^flip)^flip for y in meter.items] for x in meter.items]
        assert answer['sheet']==actual
        assert all(z in meter.items for row in actual for z in row)
        # Generation witnesses give one inclusion. Closedness gives the other.
        size = len(pack([answer,carry]))
        trace = [[a^flip,b^flip,y^flip,r] for a,b,y,r in answer['trace']]
        out = dict(status='exact',trace=trace,scans=answer['scans'],
                   program=[[a^flip,b^flip,y^flip] for a,b,y in answer['program']],
                   sheet=digest(pack([[v^flip for v in row] for row in actual])),
                   survivors=answer['survivors'],items=len(actual),size=size)
    except Cap:
        out,carry = dict(status='cap',trace=meter.log),[]
    out.update(readings=meter.readings,combinations=meter.calls,
               total=meter.calls+8*meter.readings)
    return out,carry


def queries(trace):
    return [(a,b,y) for a,b,y,r in trace if r]


def candidates(stock,trace):
    physical = set(stock)
    last = None
    i = -1
    for a,b,y,r in trace:
        if r:
            if last is not None and (a not in last or b not in last):
                yield i
            last = physical | {y}
            i += 1
        physical.add(y)


def intervene(case,live,prior):
    baseline = queries(live['trace'])
    cuts = []
    for i in candidates(case[2],live['trace']):
        other,_ = run(case,'live',prior,i)
        alt = queries(other['trace'])
        assert alt[:i+1]==baseline[:i+1]
        changed = alt[i+1:i+2]!=baseline[i+1:i+2]
        cuts.append(dict(i=i,changed=changed,delta=other['total']-live['total'],
                         status=other['status'],readings=other['readings'],
                         combinations=other['combinations'],trace=other['trace']))
    return cuts


def paired(events):
    def score(m):
        return dict(value=sum(e[m]['total'] for e in events),
                    costs={k:max(e[m][k] for e in events) for k in ('combinations','readings')})
    live = score('live')
    return dict(candidate=live,
                baseline=min((score(m) for m in MODES[1:-1]),key=lambda x:x['value']),
                signal=max(0,score('local')['value']-live['value']),
                noise=sum(any(e['live'][k]!=e['neg'][k] for k in ('total','trace','program','sheet'))
                          for e in events),valid=all(e[m]['status']=='exact' for e in events
                                                    for m in MODES),uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    plan = PLAN.read_bytes()
    cases = list(fixtures())
    events,history,packets = [],[],[]
    ledger = {}
    cpu = Counter()
    memory = {m:[] for m in MODES}
    for block,label in enumerate(json.loads(plan)['holdouts']):
        group = []
        for case in cases[8*block:8*block+8]:
            seed,d,stock,_ = case
            event = dict(seed=seed,d=d,stock=stock)
            previous = memory['live']
            for m in MODES:
                start = process_time()
                result,state = run(case,m,memory[m])
                if m=='live':
                    history.append(transition(previous,state,'retain',len(history)))
                    packet = envelope(KIND,state,history,'select new ingredient experiments')
                    packets.append(packet)
                    state = open_record(packet,digest(packet),KIND)
                    event['pin'] = digest(packet)
                event[m] = result
                memory[m] = state
                cpu[m] += process_time()-start
            start = process_time()
            event['cuts'] = intervene(case,event['live'],previous) if event['live']['status']=='exact' else []
            cpu['cuts'] += process_time()-start
            group.append(event)
        events.extend(group)
        ledger[label] = paired(group)
        print(label,[sum(e[m]['total'] for e in group) for m in MODES],ledger[label],flush=True)
    record = mode=='record'
    seal('kiln.holo',packets[-1],record)
    seal('kiln_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('kiln_pairs.json',pack(dict(plan_sha256=digest(plan),trials=['stream'],rows=ledger))+b'\n',record)
    print('packet sum and peak',sum(map(len,packets)),max(map(len,packets)),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
