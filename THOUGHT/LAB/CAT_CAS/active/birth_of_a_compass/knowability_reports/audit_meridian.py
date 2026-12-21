"""Score anonymous geometry guesses separately from certified branches.

FRAME: readout
OFF-FRAME: anonymous binary diagnosis with individually paid reference cells
CARRIER: catalytic_tape
REPRO: python3 -B audit_meridian.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering coordinates from anonymous cuts and checking their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from random import Random
from time import process_time
import json
import sys

from audit_vantage import ROOT,pack,digest,envelope,transition,open_record
from meridian import induce,indices,propose,coordinates,tree,deploy

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/011.plan.json'
KIND = 'compass.meridian.v1'
PANELS = [[(993101,(128,)),(993102,(256,))],
          [(993201,(32,16)),(993202,(64,8))],
          [(993301,(8,8,8)),(993302,(8,8,4))]]


def plate(seed,shape):
    rng = Random(seed)
    points = list(product(*(range(2*h) for h in shape)))
    probes = [(k,j) for k,h in enumerate(shape) for j in range(h)]
    rng.shuffle(points)
    rng.shuffle(probes)
    flip = rng.getrandbits(len(probes))
    rows = [flip^sum(int((x[k]+j)%(2*shape[k])<shape[k])<<i
                     for i,(k,j) in enumerate(probes)) for x in points]
    return rows,probes,points


class Meter:
    def __init__(self,rows,limit=200000):
        self.rows = rows
        self.mask = [0]*len(rows)
        self.cache = [0]*len(rows)
        self.calls = 0
        self.limit = limit
        self.trace = sha256()
        self.loan = bytearray([109,44])
        self.pin = digest(self.loan)

    def read(self,i,j):
        if self.calls>=self.limit:
            raise ValueError('cap')
        self.calls += 1
        before = self.loan[1]
        x = self.rows[i]>>j & 1
        self.loan[1] ^= x
        y = self.loan[1]^before
        self.loan[1] ^= x
        assert digest(self.loan)==self.pin
        self.trace.update(i.to_bytes(2,'little')+j.to_bytes(2,'little')+bytes([y]))
        return y

    def buy(self,i,j):
        b = 1<<j
        if not self.mask[i] & b:
            self.cache[i] |= self.read(i,j)<<j
            self.mask[i] |= b
        return self.cache[i]>>j & 1


def lesson():
    data = []
    calls = 0
    traces = []
    for i,h in enumerate((8,12,16)):
        rows,_,_ = plate(993001+i,(h,))
        sensor = Meter(rows)
        data.append(([sum(sensor.buy(r,c)<<c for c in range(h)) for r in range(len(rows))],h))
        calls += sensor.calls
        traces.append(sensor.trace.hexdigest())
    law,losses = induce(data)
    packet = envelope(KIND,law,[transition({},law,'fit reversible local sign',0)],'infer new axes')
    return packet,dict(law=law,losses=losses,training_calls=calls,pins=traces,packet=digest(packet))


def grade_coordinates(view,shape,points,probes):
    # A coordinate counts only if the entire factor and its circular
    # order are recovered up to a rotation and reflection.
    axes = []
    for g,order in view:
        for k,h in enumerate(shape):
            truth = sum(1<<j for j,(x,_) in enumerate(probes) if x==k)
            if g!=truth:
                continue
            for direction in (1,-1):
                shift = (order[0]-direction*points[0][k])%(2*h)
                if all(a==(shift+direction*p[k])%(2*h) for a,p in zip(order,points)):
                    axes.append([k,shift,direction])
                    break
    return axes


def verify(paths,meter):
    # An entirely unrelated completion of all unbought cells leaves
    # every certified route intact. Never consult the physical array.
    for i,mask in enumerate(meter.mask):
        j = 0
        steps = 0
        while j>=0:
            test,u,v = paths[j]
            assert mask>>test & 1 and steps<64
            j = v if meter.cache[i]>>test & 1 else u
            steps += 1
        assert -j-1==i


def run(board,shape,law,fee,mode,omit=None):
    rows,probes,points = board
    n,m = len(rows),len(probes)
    direct = mode in ('full','lazy','raw')
    fee = 0 if direct else fee
    meter = Meter(rows,200000-fee)
    service = Meter(rows)
    sign = law['signs'][0] if mode!='raw' else 0
    estimate = None
    groups,stages,rejects = [],[],0
    pre = [0]*n
    paths = []
    view = []
    pin = ''
    status = 'exact'
    conflicts = []
    peak = 0
    before = 0
    try:
        if mode not in ('full','lazy'):
            estimate,groups,rejects,stages = propose(meter.buy,n,m,sign,
                                         frozen=mode=='fixed',single=mode=='single',omit=omit)
            view = coordinates(estimate,groups,sign)
        pre = meter.mask[:]
        before = meter.calls
        pin = digest(pack([estimate,groups,view]))
        if estimate is None and mode!='lazy':
            planning = [sum(meter.buy(i,j)<<j for j in range(m)) for i in range(n)]
        else:
            planning = estimate
        paths,conflicts = tree(n,m,meter.buy,planning)
        verify(paths,meter)
        for i in range(n):
            answer,depth = deploy(lambda j:service.read(i,j),paths)
            assert answer==i
            peak = max(peak,depth)
    except ValueError as exc:
        status = str(exc)
    # Grade hidden state and predictions only after all branches.
    predicted = wrong = late = 0
    axes = grade_coordinates(view,shape,points,probes)
    if estimate is not None:
        predicted = n*m-before
        wrong = sum(((x^y)&~b).bit_count() for x,y,b in zip(estimate,rows,pre))
        late = sum((p^q).bit_count() for p,q in zip(meter.mask,pre))
    out = dict(mode=mode,status=status,axes=axes,groups=[g.bit_count() for g in groups],
               stages=stages,refused_unions=rejects,before=before,misses=wrong,held=predicted,
               audit=late,contradictions=sum(b.bit_count() for j,b in conflicts),
               training=fee,calibration=meter.calls+fee,deployment=service.calls,
               total=fee+meter.calls+service.calls,depth=peak,hypothesis=pin,
               calibration_pin=meter.trace.hexdigest(),service_pin=service.trace.hexdigest(),
               tree_bytes=len(pack(paths)),tree_pin=digest(pack(paths)),
               workspace_bytes=len(pack([estimate,pre,meter.mask,meter.cache,view,groups])))
    return out,dict(pre=pre,seen=meter.mask,paid=meter.cache,groups=groups,tree=paths)


def controls(board,shape,law,fee,old,proof):
    rows,tests,points = board
    full = (1<<len(tests))-1
    out = {}
    known = set(rows)
    for label in ('unseen','audited'):
        targets = [(p^s if label=='audited' else full^s)
                   for p,s in zip(proof['pre'],proof['seen'])]
        spot = next(((i,j) for i,g in enumerate(targets) for j in indices(g)
                     if rows[i]^(1<<j) not in known),None)
        if spot is None:
            out[label] = None
            continue
        i,j = spot
        changed = rows.copy()
        changed[i] ^= 1<<j
        r,_ = run((changed,tests,points),shape,law,fee,'live')
        if label=='unseen':
            assert r['calibration_pin']==old['calibration_pin'] and r['tree_pin']==old['tree_pin']
            assert r['status']=='exact' and r['misses']==old['misses']+1
        else:
            assert r['contradictions'] or r['status']!='exact'
        out[label] = [spot,r]
    changed = rows.copy()
    changed[-1] = changed[-2]
    r,_ = run((changed,tests,points),shape,law,fee,'live')
    assert r['status']=='duplicate'
    out['twin'] = r
    return out


def paired(events):
    def price(members):
        return dict(value=sum(x['total'] for x in members),
                    costs={k:max(x[k] for x in members) for k in ('calibration','deployment','depth')})
    live = [x['live'] for x in events]
    baseline = [min((x[a] for a in ('full','lazy','fixed') if x[a]['status']=='exact'),
                    key=lambda v:v['total']) for x in events]
    return dict(candidate=price(live),baseline=price(baseline),
                noise=sum(x['live']['total']!=x['neg']['total'] for x in events),
                signal=max(0,sum(x['fixed']['total']-x['live']['total'] for x in events)),
                uncertainty=0,valid=all(x[a]['status']=='exact' for x in events
                                        for a in ('live','neg','full','lazy','fixed')))


def save(name,raw,mode):
    p = ROOT/name
    if mode=='record':
        with p.open('xb') as f:
            f.write(raw)
    assert p.read_bytes()==raw
    print(name,len(raw),digest(raw),flush=True)


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = process_time()
    raw = PLAN.read_bytes()
    packet,receipt = lesson()
    save('meridian.holo',packet,mode)
    law = open_record(packet,receipt['packet'],KIND)
    fee = receipt['training_calls']
    output = [receipt]
    ledger = {}
    cpu = Counter()
    print(receipt,flush=True)
    for label,stratum in zip(json.loads(raw)['holdouts'],PANELS):
        group = []
        for seed,shape in stratum:
            truth = plate(seed,shape)
            rows,cols,points = truth
            mask = sum(1<<j for j in range(0,len(cols),2))
            event = dict(seed=seed,shape=shape,n=len(rows),m=len(cols))
            for arm in ('live','fixed','full','lazy','neg','raw','single'):
                t = process_time()
                board = ([r^mask for r in rows],cols,points) if arm=='neg' else truth
                result,proof = run(board,shape,law,fee,arm)
                cpu[arm] += process_time()-t
                event[arm] = result
                if arm=='live':
                    event['proof'] = proof
                    if seed==993101:
                        first = (board,shape,law,fee,result,proof)
            t = process_time()
            event['remove'] = []
            for size,_,_,_ in event['live']['stages'][1:]:
                a,_ = run(truth,shape,law,fee,'live',omit=size)
                event['remove'].append([size,a['total'],a['status'],a['tree_pin']])
            cpu['cuts'] += process_time()-t
            group.append(event)
            print(seed,event['live']['groups'],event['live']['axes'],
                  'wrong',event['live']['misses'],[event[a]['total'] for a in
                  ('live','fixed','full','lazy','neg','raw','single')],flush=True)
        ledger[label] = paired(group)
        output.extend(group)
        print(label,ledger[label],flush=True)
    output.append(controls(*first))
    save('meridian_stream.jsonl',b''.join(pack(row)+b'\n' for row in output),mode)
    save('meridian_pairs.json',pack(dict(plan_sha256=digest(raw),trials=['one-geometry-stream'],
                                        rows=ledger))+b'\n',mode)
    print(process_time()-start,dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
