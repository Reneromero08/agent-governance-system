"""Closed-stream meter. Erasures never train the learner.

FRAME: readout
OFF-FRAME: exact aggregate diagnosis and repair of anonymous binary channels
CARRIER: catalytic_tape
REPRO: python3 -B audit_canopy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, pricing and reusing self-generated count programs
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
from canopy import plan,diagnose,update,leaves,fee

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/015.plan.json'
KIND = 'compass.canopy.v1'
ARMS = ('live','fresh','mid','exact','single','neg')
ALL = (1<<64)-1


def incidents(label):
    rng = Random(int(label[-6:]))
    overlap = label.startswith('overlap')
    tags = []
    for _ in range(2 if overlap else 1):
        t = [i//(16 if overlap else 8) for i in range(64)]
        rng.shuffle(t)
        tags.append(t)
    a = tags[0]
    for i in range(32):
        if label.startswith('drift') and i%2:
            x,y = rng.sample(range(64),2)
            a[x],a[y] = a[y],a[x]
        bits = [rng.getrandbits(1) for _ in range(8)]
        normal = sum((bits[a[j]]^(bits[4+tags[1][j]] if overlap else 0))<<j
                     for j in range(64))
        yield normal^(1<<rng.randrange(64))


def serve(mask,state,mode):
    forest,carry,a,b = plan(state,mode)
    assert sorted(x for root in forest for x in leaves(root))==list(range(64))
    world = mask
    tape = bytearray([231])
    log = []
    def count(keys):
        assert keys and len(set(keys))==len(keys)
        old = tape[0]
        for x in keys:
            tape[0] = (tape[0]+((world>>x)&1))%256
        answer = (tape[0]-old)%256
        tape[0] = (tape[0]-answer)%256
        assert tape[0]==231
        log.append([sum(1<<x for x in keys),answer])
        return answer
    found = diagnose(forest,count)
    assert found==world
    world ^= found
    assert count(list(range(64)))==0 and world==0
    sizes = [k.bit_count() for k,_ in log]
    visits = sum(sizes)
    assert len(sizes)<=128 and visits<=4096
    bill = sum(map(fee,sizes))+found.bit_count()
    new = update(state,forest,found,mode)
    return dict(forest=forest,carry=carry,prices=[a,b],calls=len(log),visits=visits,
                total=bill,reads=log,bytes=len(pack(new))),new


def erasures(mask,prior,live):
    if not live['carry']:
        return []
    past,old = prior
    edits = []
    for i,root in enumerate(old):
        if isinstance(root,int):
            continue
        alt = old[:i]+leaves(root)+old[i+1:]
        result,_ = serve(mask,[past,alt],'live')
        edits.append(dict(root=i,delta=result['total']-live['total'],
                          changed=result['reads']!=live['reads'],pin=digest(pack(result)),
                          calls=result['calls'],visits=result['visits']))
    return edits


def differences(e):
    a,b = e['live'],e['neg']
    return ([x for x,_ in a['reads'][:-1]]!=[x for x,_ in b['reads'][:-1]]
            or a['total']-e['mask'].bit_count()!=b['total']-(ALL^e['mask']).bit_count())


def paired(group):
    def price(m):
        return dict(value=sum(e[m]['total'] for e in group),
                    costs={k:max(e[m][k] for e in group) for k in ('calls','visits')})
    a = price('live')
    b = min(map(price,ARMS[1:5]),key=lambda x:x['value'])
    return dict(candidate=a,baseline=b,signal=max(0,price('fresh')['value']-a['value']),
                noise=sum(map(differences,group)),valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    spec = PLAN.read_bytes()
    events,history,packets = [],[],[]
    scores,cpu = {},Counter()
    memory = {m:[[],[]] for m in ARMS}
    for label in json.loads(spec)['holdouts']:
        group = []
        for mask in incidents(label):
            e = dict(mask=mask)
            for m in ARMS:
                start = process_time()
                prior = memory[m]
                e[m],new = serve(mask^ALL if m=='neg' else mask,prior,m)
                cpu[m] += process_time()-start
                if m=='live':
                    start = process_time()
                    history.append(transition(prior,new,'retain',len(history)))
                    packet = envelope(KIND,new,history,'compile repair tests')
                    e['pin'] = digest(packet)
                    new = open_record(packet,e['pin'],KIND)
                    packets.append(len(packet))
                    cpu['archive'] += process_time()-start
                    start = process_time()
                    e['edits'] = erasures(mask,prior,e[m])
                    cpu['erasures'] += process_time()-start
                memory[m] = new
            group.append(e)
        events.extend(group)
        scores[label] = paired(group)
        print(label,scores[label],flush=True)
    record = mode=='record'
    seal('canopy.holo',packet,record)
    seal('canopy_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('canopy_pairs.json',pack(dict(plan_sha256=digest(spec),trials=['stream'],rows=scores))+b'\n',record)
    print('packets',sum(packets),max(packets),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
