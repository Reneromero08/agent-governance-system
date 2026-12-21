"""Check every reachable predicted/physical state pair without exposing wiring.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_vantage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating new viewpoints from violated predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from collections import Counter
from math import prod
from pathlib import Path
from random import Random
import sys
from time import process_time

from vantage import learn, project

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'self_expanding_compass'))
from geometry import envelope,open_record,pack,digest,transition
KIND = 'compass.vantage.v1'


def circuit(f):
    if f==0:
        primes = (2,3,5,7)
        def ratio(x):
            a = prod(p for i,p in enumerate(primes) if x>>i&1)
            return max(a,210//a)
        return (1,2,4,8),ratio,16
    rng = Random(973100+f)
    m = 12 if f==5 else 8
    singles = [1<<i for i in range(m)]
    extra = [rng.randrange(1,1<<m) if f==4 else rng.choice(singles) for _ in range(48-m)]
    wires = singles+extra
    rng.shuffle(wires)

    def measure(x):
        packed = x & (x>>1) & 85
        if f==2:
            return packed.bit_count()
        if f==3:
            return int(x.bit_count()>=5)
        if f==5:
            return int(x==(1<<m)-1)
        return packed
    return tuple(wires),measure,1<<m


class Switches:
    def __init__(self,wires,meter):
        self.wires = wires
        self.meter = meter
        self.tape = bytearray([133,202])
        self.pin = digest(self.tape)
        self.pulses = 0

    def apply(self,i):
        self.tape[0] ^= self.wires[i]&255
        self.tape[1] ^= self.wires[i]>>8
        self.pulses += 1

    def read(self,x):
        path = []
        while x:
            i = (x&-x).bit_length()-1
            self.apply(i)
            path.append(i)
            x &= x-1
        y = self.meter(int.from_bytes(self.tape,'little')^int.from_bytes(bytes([133,202]),"little"))
        for i in reversed(path):
            self.apply(i)
        assert digest(self.tape)==self.pin
        return y


def reachable(moves,answer):
    order = [0]
    route = {0:0}
    goal = {}
    for x in order:
        goal.setdefault(answer(x),route[x])
        for i,d in enumerate(moves):
            z = x^d
            if z not in route:
                route[z] = route[x] | (1<<i)
                order.append(z)
    return goal


def verify(model,wires,measure,width):
    if model is None:
        return dict(exact=False,states=0,controls=False)
    roles = model['roles']
    table = model['table']
    # The image of all settings under the joint state map is generated
    # by pairs. No enumeration of the 2^48 raw settings.
    todo = [(0,0)]
    seen = set(todo)
    steps = list(set(zip(wires,roles)))
    for x,y in todo:
        for a,b in steps:
            z = x^a,y^b
            if z not in seen:
                seen.add(z)
                todo.append(z)
    assert len({x for x,_ in todo})==width
    wrong = sum(measure(x)!=table[y] for x,y in todo)
    direct = reachable(wires,measure)
    plans = reachable(roles,table.__getitem__)
    controls = plans.keys()==direct.keys()
    for value,word in plans.items():
        outcome = 0
        for i,a in enumerate(wires):
            if word>>i&1:
                outcome ^= a
        if measure(outcome)!=value or word.bit_count()!=direct[value].bit_count():
            controls = False
    return dict(exact=wrong==0 and controls,controls=controls,wrong=wrong,states=len(todo),
                reachable=len(direct),actions=sorted(plans.items()),
                apply_and_restore=2*sum(w.bit_count() for w in plans.values()))


def witness(events,paid):
    for e in events:
        if e['kind']!='localized':
            continue
        # The old bank, on all its translations, could not detect d.
        y,z = e['context'],e['mate']
        d = (1<<e['button'])^e['role']
        assert y^z==d and paid[y]!=paid[z]
        assert all(paid[c^p]==paid[c^p^d] for p in e['basis'] for c in e['prior'])
        # Verify separation between every two old representatives.
        for h in e['basis'][1:]:
            assert any(paid[c^p]!=paid[c^p^h] for c in e['prior'] for p in e['basis'])
        if 'after' in e:
            assert e['after']>=2*e['before']


def trial(f,mode,incoming,ban=None):
    wires,meter,width = circuit(f)
    measure = (lambda x: 500-meter(x)) if mode=='rename' else meter
    device = Switches(wires,measure)
    start = process_time()
    result,paid = learn(len(wires),device.read,976500+f,mode,incoming,ban)
    cpu = process_time()-start
    witness(result['events'],paid)
    assert device.pulses==2*sum(x.bit_count() for x in paid)
    check = verify(result['model'],wires,measure,width)
    info = dict(**result,verified=check,calls=len(paid),pulses=device.pulses,
                working_payload=len(pack(list(paid.items()))))
    return info,list(paid.items()),cpu


def cuts(f,mem,live):
    records = []
    best = count = 0
    for x,y in zip(live['events'],live['events'][1:]):
        alt,paid,_ = trial(f,'live',mem,x['context'])
        m = alt['model']
        assert m
        a,b = y['context'],y['mate']
        lost = m['table'][project(a,m['roles'])]==m['table'][project(b,m['roles'])]
        essential = live['verified']['exact'] and not alt['verified']['exact'] and lost
        count = count+1 if essential else 0
        best = max(count,best)
        records.append(dict(ban=x['context'],later=[a,b],lost=lost,critical=essential,
                            rerun=alt,paid=digest(pack(paid))))
    return dict(cuts=records,links=best)


def census():
    stats = Counter()
    for mask in range(65536):
        values = tuple((mask>>j)&1 for j in range(16))
        result,paid = learn(4,values.__getitem__,0,full=True)
        assert result['status']=='scan' and len(paid)==16
        m = result['model']
        signatures = {tuple(values[x^j] for j in range(16)) for x in range(16)}
        assert len(m['table'])==len(signatures)
        assert all(m['table'][project(x,m['roles'])]==values[x] for x in range(16))
        witness(result['events'],paid)
        stats[len(m['table']),len(result['events'])] += 1
    return sorted(stats.items())


def seal(name,data,record):
    path = ROOT/name
    if record:
        with path.open('xb') as stream:
            stream.write(data)
    assert path.read_bytes()==data


def run(record):
    totals = census()
    print('census',totals,flush=True)
    rows = [dict(census=totals)]
    memory = {}
    history = []
    for f in range(6):
        mem = memory.get('views',[])
        results = {}
        for mode in (('live',) if not f else ('live','cold','whole','random','zero','rename')):
            incoming = mem if mode in ('live','rename') else []
            r,paid,cpu = trial(f,mode,incoming)
            results[mode] = dict(summary=r,measurements=paid)
            print(f,mode,r['status'],r['calls'],r['pulses'],len(r['events']),
                  len(r['model']['table']) if r['model'] else 0,r['verified']['exact'],
                  round(cpu,4),flush=True)
        live = results['live']['summary']
        if f:
            assert [x for x,_ in results['live']['measurements']]==[
                x for x,_ in results['rename']['measurements']]
        ablation = cuts(f,mem,live)
        rows.append(dict(family=f,prior=mem,arms=results,**ablation))
        print('links',ablation['links'],flush=True)
        new = dict(views=live['views'][1:][-4:],model=live['model'])
        history.append(transition(memory,new,'retain learned contexts and controls',f))
        packet = envelope(KIND,new,history,'revalidate only physical contexts on the next panel')
        memory = open_record(packet,digest(packet),KIND)
        assert new==memory
    data = b''.join(pack(r)+b'\n' for r in rows)
    seal('vantage_stream.jsonl',data,record)
    seal('vantage.holo',packet,record)
    print(digest(data),len(data))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
