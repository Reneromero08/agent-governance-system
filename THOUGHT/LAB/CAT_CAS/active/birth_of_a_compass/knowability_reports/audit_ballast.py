"""Public service meter. No policy may inspect the hidden residuals.

FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from itertools import product
import json
from random import Random
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from ballast import INITIAL,solve,teach

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/016.plan.json'
KIND = 'compass.ballast.v1'
MODES = ('live','largest','near','cheap','neg')


def devices(label):
    rng = Random(int(label[-6:]))
    dim = 1 if label.startswith('scalar') else 2
    diagonal = label.startswith('diagonal')
    errors = (sorted([(-1,0),(1,0),(0,-1),(0,1)]) if label.startswith('axial')
              else list(product((-1,1),repeat=dim)))
    for _ in range(24):
        offsets = [(0,)*dim]*4
        for _ in range(14):
            k = rng.randint(0,6 if dim==1 else 3)
            a = rng.randint(2**k,2**(k+1)-1)
            if dim==1:
                offsets.append((a,))
            else:
                b = rng.randint(-a,a)
                if rng.getrandbits(1):
                    a,b = b,a
                if rng.getrandbits(1):
                    a = -a
                offsets.append((a+b,a-b) if diagonal else (a,b))
        rng.shuffle(offsets)
        target = max(range(18),key=lambda i:max(map(abs,offsets[i])))
        yield offsets,target,[rng.choice(errors) for _ in offsets]


def service(offsets,target,errors,w,mode,cpu):
    dim = len(offsets[0])
    loads = [tuple(a+b for a,b in zip(v,e)) for v,e in zip(offsets,errors)]
    paid = set()
    tape = bytearray([253,19][:dim])
    pin = digest(tape)
    def read(program):
        keys = [abs(x)-1 for x in program]
        assert len(set(keys))==len(keys) and 0<=min(keys)<=max(keys)<18
        assert set(keys)-paid=={keys[-1]} and program[-1]>0
        # Both extrema exist in every component of all three alphabets.
        before = tape[:]
        for j in range(dim):
            nominal = 0
            for x,i in zip(program,keys):
                sign = 1 if x>0 else -1
                nominal += sign*(loads[i] if i in paid else offsets[i])[j]
                tape[j] = (tape[j]+sign*loads[i][j])%256
            assert nominal==0
        answer = tuple((a-b+128)%256-128 for a,b in zip(tape,before))
        assert max(map(abs,answer))<=1 and answer==errors[keys[-1]]
        for j,a in enumerate(answer):
            tape[j] = (tape[j]-a)%256
        assert digest(tape)==pin
        paid.add(keys[-1])
        return answer

    start = process_time()
    log,known,menus,peak = solve(offsets,target,w,read)
    cpu[mode] += process_time()-start
    assert set(known)==paid
    solved = target in paid
    if not solved:
        sums = {(0,)*dim}
        for i in paid:
            sums = {tuple(a+s*b for a,b in zip(x,loads[i]))
                    for s in (-1,0,1) for x in sums}
        assert all(v not in sums for i,v in enumerate(offsets) if i not in paid)
    contacts = sum(len(row[0]) for row in log)
    assert len(log)<=18 and contacts<=171
    out = dict(log=log,solved=solved,peak=peak,contacts=contacts,reads=len(log),
               total=contacts+4*len(log)*dim)
    if mode in ('live','neg'):
        start = process_time()
        w,keep,pairs,work = teach(offsets,target,w,known,menus)
        cpu[mode+'_teach'] += process_time()-start
        out.update(keep=keep,pairs=pairs,work=work,weights=w)
    return out,w


def paired(group):
    def price(m):
        return dict(value=sum(e[m]['total'] for e in group),
                    costs={k:max(e[m][k] for e in group) for k in ('reads','contacts')})
    a = price('live')
    b = min(map(price,MODES[1:4]),key=lambda x:x['value'])
    def trace(m):
        return (m['total'],[p for p,_ in m['log']])
    noise = sum(trace(e['live'])!=trace(e['neg']) for e in group)
    return dict(candidate=a,baseline=b,signal=max(0,price('largest')['value']-a['value']),
                noise=noise,valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    spec = PLAN.read_bytes()
    events,history,packets = [],[],[]
    scores,cpu = {},Counter()
    memory = {m:INITIAL[:] for m in MODES}
    memory['near'] = [0,0,1,0,0]
    memory['cheap'] = [0,0,0,1,0]
    for label in json.loads(spec)['holdouts']:
        group = []
        for offsets,target,errors in devices(label):
            e = dict(offsets=offsets,target=target,errors=errors)
            for m in MODES:
                def orient(rows):
                    return [tuple(-x for x in v) for v in rows] if m=='neg' else rows
                prior = memory[m]
                e[m],new = service(orient(offsets),target,orient(errors),prior,m,cpu)
                if m=='live':
                    start = process_time()
                    history.append(transition(prior,new,'self-replay',len(history)))
                    packet = envelope(KIND,new,history,'rank safe readings')
                    e['pin'] = digest(packet)
                    new = open_record(packet,e['pin'],KIND)
                    packets.append(len(packet))
                    cpu['archive'] += process_time()-start
                memory[m] = new
            assert len({e[m]['solved'] for m in MODES})==1
            group.append(e)
        events.extend(group)
        scores[label] = paired(group)
        print(label,scores[label],flush=True)
    record = mode=='record'
    seal('ballast.holo',packet,record)
    seal('ballast_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('ballast_pairs.json',pack(dict(plan_sha256=digest(spec),trials=['stream'],rows=scores))+b'\n',record)
    print('packets',sum(packets),max(packets),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
