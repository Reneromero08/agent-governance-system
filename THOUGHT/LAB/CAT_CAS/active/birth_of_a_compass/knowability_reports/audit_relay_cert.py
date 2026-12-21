"""Verify the implications of paid negatives independently of the true wiring.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay_cert.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using measured contradictions to design later tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
from time import process_time
import json
import sys

from audit_vantage import (ROOT, Switches, circuit, verify, open_record,
                           pack, digest, envelope, transition)
from relay_cert import N, CAP, learn, sample_size

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/009.plan.json'
KIND = 'compass.relay_certificate.v1'
PIN = '993ef89cf09a0bb4e15cfb9318037bfabab3e42c876dbb864a42760aea16b6f2'
ARMS = ('live','direct','shuffle','cold','rename')


def device(seed):
    if seed==0:
        return circuit(5)
    if seed==1:
        w,_,size = circuit(5)
        return w,lambda x:0,size
    f = (seed-984101)//2
    m = (8,10,12)[f]
    rng = Random(seed)
    basic = [1<<i for i in range(m)]
    switches = basic+[rng.randrange(1,1<<m) if f==1 else rng.choice(basic)
                      for _ in range(N-m)]
    rng.shuffle(switches)
    goal = rng.randrange(1,1<<m)
    def meter(x):
        if f==2:
            return int(x==goal)
        both = x & (x>>1) & 341
        return both if f else both.bit_count()
    return switches,meter,1<<m


def evidence(bound,result,paid,proof,dead):
    # No physical model, buttons' roles or output type given to the verifier.
    points = [0]
    chains = {}
    for event in result['events']:
        if 'rank' not in event:
            continue
        bit = 1<<event['button']
        assert bit not in points
        for p in points:
            d = bit^p
            y,parent = proof[d]
            assert paid[y]!=paid[y^d]
            chains[d] = (chains[parent] if parent is not None else [])+[d]
        points += [bit^p for p in points]
    assert set(points)=={0,*proof}
    longest = max(chains.values(),key=len,default=[])
    m = result['model']
    if result['status']!='certified':
        assert m is None
        return longest
    assert len(points)==bound and points==m['points']
    assert m['table']==[paid[p] for p in points] and len(m['roles'])==N
    for i,j in enumerate(m['roles']):
        bit = 1<<i
        assert 0<=j<bound
        if bit in points:
            assert points[j]==bit
            continue
        for p in points:
            if p==points[j]:
                continue
            y,_ = dead[i][p]
            assert paid[y]!=paid[y^bit^p]
    return longest


def trial(seed,mode,memory,ban=None):
    wires,meter,bound = device(seed)
    sense = meter if mode!='rename' else lambda x:1000-meter(x)
    dev = Switches(wires,sense)
    start = process_time()
    result,paid,proof,dead,state = learn(dev.read,bound,memory,seed+553010,mode,ban)
    cpu = process_time()-start
    path = evidence(bound,result,paid,proof,dead)
    truth = verify(result['model'],wires,sense,bound)
    assert truth['exact']==(result['status']=='certified')
    assert dev.pulses==sum(2*x.bit_count() for x in paid) and len(paid)<=CAP
    raw = pack(list(paid.items()))
    cert = pack([list(proof.items()),[list(d.items()) for d in dead]])
    bill = dev.pulses+len(paid)+truth.get('apply_and_restore',0)
    summary = dict(**result,check=truth,bill=bill if truth['exact'] else 3880000,
                   actual=bill,path=path,raw=digest(raw),raw_bytes=len(raw),
                   proof=digest(cert),proof_bytes=len(cert),pulses=dev.pulses,
                   trace=digest(pack(list(paid))),state=state)
    return summary,paid,cpu


def ancestry(seed,memory,summary):
    path = summary['path']
    cuts = []
    best = count = 0
    for parent,child in zip(path,path[1:]):
        alt,paid,_ = trial(seed,'live',memory,parent)
        absent = not any(x^child in paid and paid[x^child]!=v for x,v in paid.items())
        link = absent and summary['check']['exact'] and not alt['check']['exact']
        count = count+1 if link else 0
        best = max(count,best)
        cuts.append(dict(parent=parent,child=child,absent=absent,necessary=link,
                         bill=alt['bill'],status=alt['status'],pin=digest(pack(alt))))
    return dict(tested=cuts,links=best)


def finite():
    laws = []
    for m in range(256):
        values = tuple((m>>x)&1 for x in range(8))
        states = {tuple(values[x^j] for x in range(8)) for j in range(8)}
        laws.append(len(states))
    tight = Counter()
    for a,b in combinations(range(256),2):
        bound = max(laws[a],laws[b])
        mass = (a^b).bit_count()
        assert bound*mass>=8
        if bound*mass==8:
            tight[bound] += 1
    return dict(tight=dict(tight),cases=32640)


def write(name,data,record):
    p = ROOT/name
    if record:
        with p.open('xb') as f:
            f.write(data)
    assert p.read_bytes()==data


def diagnostic(seed,memory):
    r,paid,cpu = trial(seed,'live',memory)
    print('diagnostic',seed,r['status'],r['calls'],r['pulses'],r['path'],round(cpu,3),flush=True)
    if seed==1:
        assert r['status']=='sample_only' and r['work']['draws']==sample_size(4096)
    return dict(summary=r,paid=list(paid.items()))


def run(record):
    frozen = PLAN.read_bytes()
    previous = open_record((ROOT/'vantage.holo').read_bytes(),PIN,'compass.vantage.v1')
    assert previous['model']['table']==[0] and not any(previous['model']['roles'])
    base = dict(order=list(range(N)),views=previous['views'])
    start = dict(census=finite(),retrospective=diagnostic(0,base))
    history = []
    states = {arm:base for arm in ARMS}
    rows = {}
    events = [start]
    for j,name in enumerate(json.loads(frozen)['holdouts']):
        group = []
        for seed in (984101+2*j,984102+2*j):
            inputs = states['live']
            output = {}
            for arm in ARMS:
                before = {} if arm=='cold' else states[arm]
                r,paid,cpu = trial(seed,arm,before)
                output[arm] = r
                states[arm] = r['state']
                if arm=='live':
                    measured = list(paid.items())
                    history.append(transition(before,r['state'],'order next challenges',len(history)))
                    packet = envelope(KIND,r['state'],history,'transfer suggestions without truth labels')
                    states[arm] = open_record(packet,digest(packet),KIND)
                    assert states[arm]==r['state']
                print(seed,arm,r['status'],r['calls'],r['bill'],len(r['path'])-1,round(cpu,3),flush=True)
            cuts = ancestry(seed,inputs,output['live'])
            print('links',cuts['links'],flush=True)
            group.append(output)
            events.append(dict(seed=seed,arms=output,prior=inputs,live_paid=measured,**cuts))
        def cost(arm):
            return dict(value=sum(x[arm]['bill'] for x in group),
                        costs=dict(readings=max(x[arm]['calls'] for x in group),
                                   dimensions=max(x[arm]['rank'] for x in group),buttons=N))
        candidate = cost('live')
        baseline = min(map(cost,['direct','shuffle']),key=lambda x:x['value'])
        rows[name] = dict(candidate=candidate,baseline=baseline,uncertainty=0,
                          valid=all(x['live']['check']['exact'] for x in group),
                          signal=max(0,cost('direct')['value']-candidate['value']),
                          noise=sum(x['live']['trace']!=x['rename']['trace'] for x in group))
    events.append(dict(refusal=diagnostic(1,states['live'])))
    data = b''.join(pack(x)+b'\n' for x in events)
    write('relay_cert_stream.jsonl',data,record)
    write('relay_cert.holo',packet,record)
    write('relay_cert_pairs.json',pack(dict(plan_sha256=digest(frozen),
          trials=['one-witness-stream'],rows=rows))+b'\n',record)
    print(digest(data),len(data))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
