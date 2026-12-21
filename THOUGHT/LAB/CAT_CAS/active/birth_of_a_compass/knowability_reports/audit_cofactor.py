"""One ordered stream with exact stop at the first missed threshold.

FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B audit_cofactor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
import json
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import ROOT, pack, digest, envelope, open_record, transition
from audit_graft import seal
from cofactor import learn
from cofactor_check import certify, controls


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/019.plan.json'
KIND = 'compass.cofactor.v1'
MODES = ('live','mid','single','direct','neg')


def site(label):
    rng = Random(int(label[-7:]))
    spec = []
    for j in range(16):
        kind = ('cover','graph','cap')[j%3] if label.startswith('mixed') else label[:-7]
        if kind == 'cover':
            items = [rng.randrange(1,32) for _ in range(12)]
        elif kind == 'graph':
            items = [rng.sample(range(5),2) for _ in range(12)]
        else:
            assert kind == 'cap'
            items = [rng.choice((2,3))]*12
        spec.extend([j,kind,item] for item in items)
    rng.shuffle(spec)
    return spec


def service(spec, reverse):
    tape = bytearray([173,92])
    pin = bytes(tape)
    key = 1023 if reverse else 0

    def read(x):
        unions, counts, components = {}, Counter(), {}
        total = 0
        while x:
            b = x & -x
            x ^= b
            j,k,v = spec[b.bit_length()-1]
            if k == 'cover':
                unions[j] = unions.get(j,0) | v
            elif k == 'cap':
                counts[j] = min(counts[j]+1,v)
            else:
                forest = components.setdefault(j,[{i} for i in range(5)])
                a,b = [next(c for c in forest if h in c) for h in v]
                if a != b:
                    forest.remove(b)
                    a.update(b)
                    total += 1
        total += sum(counts.values()) + sum(a.bit_count() for a in unions.values())
        assert 0 <= total <= 1023
        wire = total ^ key
        tape[0] ^= wire & 255
        tape[1] ^= wire >> 8
        answer = ((tape[0]^pin[0]) | ((tape[1]^pin[1])<<8)) ^ key
        tape[1] ^= wire >> 8
        tape[0] ^= wire & 255
        assert bytes(tape) == pin
        return answer
    return read


def paired(e):
    def price(m):
        return dict(value=e[m]['total'], costs={k:e[m][k] for k in ('calls','visits')})
    return dict(candidate=price('live'),
                baseline=min(map(price,MODES[1:4]),key=lambda r:r['value']),
                signal=max(0,e['mid']['total']-e['live']['total']),
                noise=int(e['live'] != e['neg']), valid=True, uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    record = mode == 'record'
    if record:
        assert not PLAN.with_suffix('').with_suffix('.stop.json').exists()
        assert not (ROOT/'cofactor_pairs.json').exists()
    controls()
    plan = PLAN.read_bytes()
    protocol = json.loads(plan)
    priors = {m:{} for m in MODES}
    events, history, scores, cpu = [], [], {}, Counter()
    for label in protocol['holdouts']:
        start = process_time()
        spec = site(label)
        e = dict(spec=spec,label=label)
        cpu['setup'] += process_time()-start
        for m in MODES:
            start = process_time()
            prior = priors[m]
            learned = {k:v[:] for k,v in prior.items()}
            result, parts = learn(len(spec),learned,service(spec,m=='neg'),m)
            cpu[m] += process_time()-start
            e[m] = result
            start = process_time()
            if m == 'live':
                history.append(transition(prior,learned,'couplings',len(history)))
                packet = envelope(KIND,learned,history,'compile omission probes')
                e['pin'] = digest(packet)
                e['bytes'] = len(packet)
                learned = open_record(packet,e['pin'],KIND)
                cpu['archive'] += process_time()-start
            priors[m] = learned
            assert [s[1] for s in result['steps']] == [s[1] for s in e['live']['steps']]
        start = process_time()
        e['certificate'] = certify(spec,e['live'])
        for m in MODES[1:]:
            assert certify(spec,e[m]) == e['certificate']
        cpu['verify'] += process_time()-start
        row = paired(e)
        scores[label] = row
        events.append(e)
        print(label,[(m,e[m]['total'],e[m]['calls']) for m in MODES],row,flush=True)
        if (row['baseline']['value']-row['candidate']['value'] < protocol['min_effect']
                or row['signal'] < protocol['min_signal'] or row['noise'] > protocol['max_noise']):
            print('STOP at',label,flush=True)
            break
    start = process_time()
    seal('cofactor.holo',packet,record)
    seal('cofactor_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('cofactor_pairs.json',pack(dict(plan_sha256=digest(plan),trials=['ordered'],rows=scores))+b'\n',record)
    cpu['seal'] += process_time()-start
    print(dict(cpu),getrusage(RUSAGE_SELF).ru_maxrss,'KiB peak')


if __name__ == '__main__':
    main(sys.argv[1])
