"""Sealed service registry and full counterfactual replanning.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_keystone.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, prospective cut discovery and self-designed threshold tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
import json
from random import Random
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from audit_ballast import devices
from ballast_check import Audit
from keystone import order,cheapest

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/017.plan.json'
KIND = 'compass.keystone.v1'
ARMS = ('live','linear','binary','uniform','direct','neg')


def fixtures(label):
    rng = Random(int(label[-6:])+(1 if label.startswith('balance') else 0))
    source = devices('axial999301')
    for _ in range(12):
        if label.startswith('supply'):
            n = 40
            spec = dict(groups=[rng.sample(range(n),rng.randint(2,6)) for _ in range(9)])
        elif label.startswith('network'):
            n = 64
            spec = dict(arcs=[rng.sample(range(7),2) for _ in range(n)])
        else:
            n = 17
            a,t,e = next(source)
            spec = dict(offsets=a,target=t,errors=e)
        yield spec,[[rng.randint(1,40) for _ in range(n)] for _ in range(4)]


def service(spec):
    if 'groups' in spec:
        gs = [sum(1<<j for j in group) for group in spec['groups']]
        return lambda q: int(all(q&g for g in gs))
    if 'arcs' in spec:
        def connects(q):
            reached = {0}
            for _ in range(6):
                reached.update(v for i,(u,v) in enumerate(spec['arcs']) if u in reached and q>>i&1)
            return int(len(reached)==7)
        return connects
    dev = Audit(spec)
    keys = [i for i in range(18) if i!=dev.t]
    def balance(q):
        span = dev.origin
        pending = {j for i,j in enumerate(keys) if q>>i&1}
        while not span&dev.bits[dev.t]:
            ready = {j for j in pending if span&dev.bits[j]}
            if not ready:
                return 0
            pending -= ready
            for j in ready:
                span |= dev.add(span,j)
        return 1
    return balance


def fee(rows):
    return sum(64+q.bit_count() for q,_ in rows)


def meter(test,neg):
    tape = bytearray([229])
    pin = digest(tape)
    def read(q):
        tape[0] ^= test(q)^neg
        wire = tape[0]^229
        tape[0] ^= wire
        assert digest(tape)==pin
        return wire^neg
    return read


def edits(saved,log,result,blocks,prices,read):
    out = []
    for i,((prior,w),block) in enumerate(zip(saved,blocks,strict=True)):
        left,right = block['begin'],block['end']
        assert left==len(prior)
        nxt = blocks[i+1]['proposal'] if i+1<len(blocks) else result
        alt = cheapest(prices,prior)
        assert alt is not None
        unseen = all(q!=alt for q,_ in log[:right])
        answer,_ = order(prices,prior,w,'live',read)
        assert answer==result
        assert len(prior)<=4096 and sum(q.bit_count() for q,_ in prior)<=262144
        added = fee(prior[left:])
        delta = added-fee(log[right:])
        out.append(dict(first=alt,changed=alt!=nxt,unseen=unseen,delta=delta,
                        net=delta-fee(log[left:right]),calls=len(prior)-left,
                        total=added,pin=digest(pack(prior[left:]))))
    return out


def run(test,lists,mode,state,history,packets,cpu):
    log,orders = [],[]
    read = meter(test,int(mode=='neg'))
    for prices in lists:
        saved = []
        def snapshot(prior,w):
            saved.append((prior[:],[h[:] for h in w]))
        new = [h[:] for h in state]
        start = process_time()
        answer,blocks = order(prices,log,new,mode,read,snapshot if mode=='live' else None)
        cpu[mode] += process_time()-start
        info = dict(answer=answer,end=len(log),blocks=blocks)
        if mode=='live':
            start = process_time()
            history.append(transition(state,new,'threshold',len(history)))
            packet = envelope(KIND,new,history,'compile boundary experiments')
            info['pin'] = digest(packet)
            packets.append(packet)
            new = open_record(packet,info['pin'],KIND)
            cpu['archive'] += process_time()-start
            start = process_time()
            info['edits'] = edits(saved,log,answer,blocks,prices,read)
            cpu['edits'] += process_time()-start
        orders.append(info)
        state = new
    visits = sum(q.bit_count() for q,_ in log)
    assert len(log)<=4096 and visits<=262144
    return dict(log=log,orders=orders,calls=len(log),visits=visits,total=fee(log)),state


def paired(group):
    def price(m):
        return dict(value=sum(e[m]['total'] for e in group),
                    costs={k:max(e[m][k] for e in group) for k in ('calls','visits')})
    a = price('live')
    b = min(map(price,ARMS[1:5]),key=lambda x:x['value'])
    noise = sum(e['live']['log'][:x['end']]!=e['neg']['log'][:y['end']] or x['answer']!=y['answer']
                for e in group for x,y in zip(e['live']['orders'],e['neg']['orders'],strict=True))
    return dict(candidate=a,baseline=b,signal=max(0,price('uniform')['value']-a['value']),
                noise=noise,valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    plan = PLAN.read_bytes()
    events,history,packets = [],[],[]
    scores,cpu = {},Counter()
    state = {m:[[0]*64,[0]*64] for m in ARMS}
    for label in json.loads(plan)['holdouts']:
        group = []
        for i,(spec,lists) in enumerate(fixtures(label)):
            test = service(spec)
            e = dict(spec=spec,prices=lists)
            for m in ARMS:
                e[m],state[m] = run(test,lists,m,state[m],history,packets,cpu)
            assert len({tuple(x['answer'] for x in e[m]['orders']) for m in ARMS})==1
            group.append(e)
            print(label,i+1,[e[m]['calls'] for m in ARMS],flush=True)
        events.extend(group)
        scores[label] = paired(group)
        print(scores[label],flush=True)
    record = mode=='record'
    seal('keystone.holo',packets[-1],record)
    seal('keystone_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('keystone_pairs.json',pack(dict(plan_sha256=digest(plan),trials=['stream'],rows=scores))+b'\n',record)
    print('packets',sum(map(len,packets)),max(map(len,packets)),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
