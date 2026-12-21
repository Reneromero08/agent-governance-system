"""Sealed two-batch services. Interventions are on independent copies of state.

FRAME: readout
OFF-FRAME: one-bit launch decisions on anonymous monotone services
CARRIER: catalytic_tape
REPRO: python3 -B audit_junction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing joint experiments from competing demands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from itertools import product,permutations
import json
from random import Random
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from audit_keystone import service,meter,fee
from junction import frontier,batch,choose

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/018.plan.json'
KIND = 'compass.junction.v1'
MODES = ('live','endpoint','serial','binary','neg')


def sites(label):
    rng = Random(int(label[-7:]))
    for _ in range(8):
        if label.startswith('supply'):
            n = 40
            spec = dict(groups=[rng.sample(range(n),rng.randint(2,6)) for _ in range(9)])
        elif label.startswith('network'):
            n = 64
            spec = dict(arcs=[rng.sample(range(7),2) for _ in range(n)])
        else:
            n = 16
            edges = list(product(range(4),repeat=2))
            rng.shuffle(edges)
            spec = dict(edges=edges)
        yield spec,[[[rng.randint(1,40) for _ in range(n)] for _ in range(12)]
                    for _ in range(2)]


def oracle(spec):
    if 'edges' not in spec:
        return service(spec)
    edges = spec['edges']
    masks = [sum(1<<edges.index((i,j)) for i,j in enumerate(p)) for p in permutations(range(4))]
    return lambda x:int(any(x&m==m for m in masks))


def run(prices,test,prior,mode,cpu,history=None,packets=None):
    log,parts = [],[]
    read = meter(test,int(mode=='neg'))
    for i,menu in enumerate(prices):
        start = process_time()
        state = [h[:] for h in prior]
        part = batch(menu,log,state,'live' if mode=='swap' else mode,read,mode=='swap' and i==0)
        assert len(log)<=4096 and sum(x.bit_count() for x,_ in log)<=262144
        part['fee'] = fee(log[parts[-1]['end'] if parts else 0:])
        cpu[mode] += process_time()-start
        if mode=='live' and history is not None:
            start = process_time()
            history.append(transition(prior,state,'dual',len(history)))
            packet = envelope(KIND,state,history,'choose joint question')
            part['pin'] = digest(packet)
            packets.append(packet)
            state = open_record(packet,part['pin'],KIND)
            cpu['archive'] += process_time()-start
        parts.append(part)
        prior = state
    return dict(log=log,parts=parts,total=fee(log),calls=len(log),visits=fee(log)-64*len(log)),prior


def links(prices,record):
    log = record['log']
    for part,menu in zip(record['parts'],prices):
        full = (1<<len(menu[0]))-1
        steps = part['steps']
        for s,t in zip(steps,steps[1:]):
            a,b = s['begin']+1,s['end']
            if a==b:
                s['link'] = [False,False]
                continue
            early = log[:a]
            _,ls,ds = frontier(menu,early)
            changed = (bool(ls or ds) and choose(ls,ds,full,early,'live')!=log[t['begin']][0])
            _,left,right = frontier(menu,early+log[b:part['end']])
            s['link'] = [changed,bool(left or right)]


def paired(group):
    def price(m):
        return dict(value=sum(e[m]['total'] for e in group),
                    costs={k:max(e[m][k] for e in group) for k in ('calls','visits')})
    a = price('live')
    b = min(map(price,MODES[1:4]),key=lambda x:x['value'])
    def tag(r):
        return r['total'],r['log'],[(p['end'],p['answer']) for p in r['parts']]
    return dict(candidate=a,baseline=b,signal=max(0,price('endpoint')['value']-a['value']),
                noise=sum(tag(e['live'])!=tag(e['neg']) for e in group),valid=True,uncertainty=0)


def main(mode):
    # The registered trial stopped after supply. Never open remaining
    # strata through an old CLI or a programmatic replay request.
    if PLAN.with_name('018.stop.json').exists():
        if mode!='check':
            raise SystemExit('018 closed on the supply margin. Only check is available.')
        from junction_prefix import main as verify_supply
        return verify_supply('check')
    assert __debug__ and mode in ('record','check')
    spec = PLAN.read_bytes()
    events,history,packets = [],[],[]
    state = {m:[[0]*64,[0]*64] for m in MODES}
    scores,cpu = {},Counter()
    for label in json.loads(spec)['holdouts']:
        group = []
        for i,(site,prices) in enumerate(sites(label)):
            e = dict(site=site,prices=prices)
            test = oracle(site)
            saved = state['live']
            for m in MODES:
                e[m],state[m] = run(prices,test,state[m],m,cpu,history,packets)
            if any(s['new'] for s in e['live']['parts'][0]['steps']):
                e['swap'],_ = run(prices,test,saved,'swap',cpu)
            for m in MODES+('swap',):
                if m in e:
                    assert [p['answer'] for p in e[m]['parts']]==[p['answer'] for p in e['live']['parts']]
            start = process_time()
            links(prices,e['live'])
            cpu['links'] += process_time()-start
            group.append(e)
            print(label,i+1,[e[m]['calls'] for m in MODES],flush=True)
        scores[label] = paired(group)
        print(scores[label],flush=True)
        events.extend(group)
    record = mode=='record'
    seal('junction.holo',packets[-1],record)
    seal('junction_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('junction_pairs.json',pack(dict(plan_sha256=digest(spec),trials=['stream'],rows=scores))+b'\n',record)
    print('packets',sum(map(len,packets)),max(map(len,packets)),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
