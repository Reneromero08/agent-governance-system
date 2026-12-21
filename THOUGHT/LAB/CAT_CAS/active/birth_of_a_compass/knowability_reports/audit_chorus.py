"""Frozen stream with separate instruments and local representation removals.

FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim
"""
from collections import Counter
import json
from random import Random
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from chorus import learn,audit,predict

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/014.plan.json'
KIND = 'compass.chorus.v1'
ARMS = ('live','two','group','bits','single','cold','neg')


def fixtures():
    for first,widths in [(996101,[2,3]*3),(996201,[3,4,5]*2),(996301,[2,3]*3)]:
        rng = Random(first-1)
        positions = [list(range(12)) for _ in widths]
        for order in positions:
            rng.shuffle(order)
        for offset in range(6):
            if offset in (2,4):
                order = positions[offset]
                order[0],order[-1] = order[-1],order[0]
            r = Random(first+offset)
            truth = [0]*4096
            for k,w in enumerate(widths):
                while True:
                    f = r.getrandbits(1<<w)
                    if all(any(((f>>i)^(f>>(i^(1<<j))))&1 for i in range(1<<w))
                           for j in range(w)):
                        break
                for x in range(4096):
                    t = sum(((x>>j)&1)<<p for p,j in enumerate(positions[k][:w]))
                    truth[x] |= ((f>>t)&1)<<k
            stock = r.sample(range(64),3)
            faults = []
            if first==996301:
                for x in r.sample(range(4096),6):
                    k = r.randrange(6)
                    truth[x] ^= 1<<k
                    faults.append([x,k])
            yield first+offset,stock,truth,faults


class CounterBank:
    def __init__(self,truth,flip,held):
        self.truth = truth
        self.flip = flip
        self.held = set(held)
        self.mixes = self.bits = self.calls = 0
        self.loan = bytearray([237,135,31,202,17,87,201,75,89,63,117,154])
        self.pin = digest(self.loan)
        self.ledger = []
        self.variants = []
        self.edits = []

    def value(self,x):
        assert x%64 in self.held and x//64 in self.held
        return self.truth[x^(4095 if self.flip else 0)]^self.flip

    def prepare(self,a,b):
        self.mixes += 1
        old = self.loan[0]
        self.loan[0] ^= self.value(a+64*b)
        item = old ^ self.loan[0]
        self.held.add(item)
        self.loan[0] ^= item
        assert digest(self.loan)==self.pin

    def intervene(self,k,old,rows,block,bit):
        other = predict(rows,old,block,0)
        self.variants.append((k,old,[i for i,(a,b) in enumerate(zip(bit,other)) if a!=b]))

    def begin(self,block,pred):
        self.block,self.pred = block,pred
        self.requests = []
        self.start = self.mixes,self.bits

    def read(self,ids):
        n = len(ids)
        assert n and len(set(ids))==n
        self.calls += 1
        self.mixes += n
        self.bits += n.bit_length()*6
        old = [int.from_bytes(self.loan[i:i+2],'little') for i in range(0,12,2)]
        accum = old.copy()
        for i in ids:
            v = self.value(self.block[i])
            for k in range(6):
                accum[k] += (v>>k)&1
        self.loan[:] = b''.join((v%65536).to_bytes(2,'little') for v in accum)
        out = []
        for k in range(6):
            now = int.from_bytes(self.loan[2*k:2*k+2],'little')
            c = (now-old[k])%65536
            out.append(c)
            self.loan[2*k:2*k+2] = ((now-c)%65536).to_bytes(2,'little')
        assert digest(self.loan)==self.pin and all(c<=n for c in out)
        self.requests.append([ids,[n-c for c in out] if self.flip else out])
        return out

    def end(self):
        idx = len(self.ledger)
        self.ledger.append(self.requests)
        mixes = self.mixes-self.start[0]
        bits = self.bits-self.start[1]
        price = mixes+8*(bits//6)
        for k,old,diff in self.variants:
            tmp = CounterBank(self.truth,self.flip,self.held)
            pred = self.pred.copy()
            for i in diff:
                pred[i] ^= 1<<k
            tmp.begin(self.block,pred)
            actual,method = audit(pred,tmp.read,'live')
            assert actual==[self.value(x) for x in self.block]
            self.edits.append(dict(block=idx,field=k,old=old,changed=tmp.requests!=self.requests,
                                   delta=tmp.mixes+8*(tmp.bits//6)-price,proof=method,
                                   bits=tmp.bits,mixes=tmp.mixes,pin=digest(pack(tmp.requests))))
        self.variants = []
        return dict(mixes=mixes,bits=bits,price=price,calls=len(self.requests))


def run(case,mode,prior):
    seed,stock,truth,_ = case
    flip = 63 if mode=='neg' else 0
    initial = [x^flip for x in stock]
    meter = CounterBank(truth,flip,initial)
    cat,program,log,masks,witness = learn(initial,prior,meter,mode,
                                           meter.intervene if mode=='live' else None)
    meter.held = set(initial)
    for a,b,v in program:
        meter.prepare(a,b)
        assert meter.value(a+64*b)==v
    assert len(meter.held)==len(program)+3
    assert {a+64*b for a in meter.held for b in meter.held}==set(cat)
    assert all(meter.value(x)==v and v in meter.held for x,v in cat.items())
    decoded = [[a^flip,b^flip,v^flip] for a,b,v in program]
    out = dict(blocks=log,masks=masks,calls=meter.calls,mixes=meter.mixes,bits=meter.bits,
               total=meter.mixes+8*(meter.bits//6),pin=digest(pack(meter.ledger)),
               items=len(meter.held),program=decoded,
               serialized=len(pack([program,masks,log,sorted(cat.items()),witness])))
    if mode=='live':
        out.update(receipts=meter.ledger,edits=meter.edits,witness=witness)
    return out,masks


def paired(group):
    def price(m):
        return dict(value=sum(e[m]['total'] for e in group),
                    costs={k:max(e[m][k] for e in group) for k in ('mixes','bits')})
    a = price('live')
    b = min(map(price,ARMS[1:5]),key=lambda x:x['value'])
    noise = sum(any(e['live'][k]!=e['neg'][k] for k in ('program','pin','total'))
                for e in group)
    return dict(candidate=a,baseline=b,signal=max(0,price('two')['value']-a['value']),
                noise=noise,valid=all(e[m][k]<=500000 for e in group for m in ARMS
                                     for k in ('mixes','bits')),uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    plan = PLAN.read_bytes()
    cases = list(fixtures())
    events,history,packets = [],[],[]
    scores = {}
    cpu = Counter()
    carry = {m:[0]*6 for m in ARMS}
    for b,label in enumerate(json.loads(plan)['holdouts']):
        group = []
        for case in cases[6*b:6*b+6]:
            e = dict(seed=case[0],stock=case[1],faults=case[3])
            for m in ARMS:
                start = process_time()
                prior = carry[m]
                e[m],new = run(case,m,prior)
                if m=='live':
                    history.append(transition(prior,new,'projection',len(history)))
                    packet = envelope(KIND,new,history,'design count tests')
                    e['pin'] = digest(packet)
                    packets.append(packet)
                    new = open_record(packet,e['pin'],KIND)
                if m!='cold':
                    carry[m] = new
                cpu[m] += process_time()-start
            print(e['seed'],e['live']['items'],[e[m]['total'] for m in ARMS],flush=True)
            group.append(e)
        events.extend(group)
        scores[label] = paired(group)
        print(label,scores[label],flush=True)
    record = mode=='record'
    seal('chorus.holo',packets[-1],record)
    seal('chorus_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('chorus_pairs.json',pack(dict(plan_sha256=digest(plan),trials=['stream'],rows=scores))+b'\n',record)
    print('packets',sum(map(len,packets)),max(map(len,packets)),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
