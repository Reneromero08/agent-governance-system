"""Frozen stream. Only the public wiring and paid readouts reach the learner.

FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B audit_folio.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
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
from folio import learn
from folio_check import certify, causal


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/020.plan.json'
KIND = 'compass.folio.v1'
MODES = ('live','single','uniform','cold','neg')


def draw(rng, chance, ports):
    if not ports or (len(ports)<=2 and rng.random()<chance):
        return rng.randrange(2)
    p = rng.choice(ports)
    rest = [i for i in ports if i!=p]
    return [p,draw(rng,chance,rest),draw(rng,chance,rest)]


def sheets(label):
    rng = Random(int(label[-7:]))
    chance,groups = {'mixed':(0.3,4),'dense':(0,6),'short':(0.65,8)}[label[:-7]]
    ops = [label[0]+str(i) for i in range(24)]
    machine = {k:draw(rng,chance,list(range(4))) for k in ops}
    n = 2+8*groups
    for offset in (0,4,8,12):
        wiring = []
        for j in range(groups):
            sources = [0,1]+list(range(2+8*j,10+8*j))
            for _ in range(12):
                wiring.append([rng.choice(ops[offset:offset+12]),rng.sample(sources,4)])
                sources.append(n+len(wiring)-1)
        yield dict(n=n,machine=machine,wiring=wiring)


def meter(sheet, total, reverse):
    tape = bytearray([193,87])
    pin = bytes(tape)
    def wire(v):
        tape[0] ^= v
        result = tape[0]^pin[0]
        tape[0] ^= v
        return result
    def read(mask):
        total['calls'] += 1
        assert total['calls'] <= 512 and 0 <= mask < 1<<sheet['n']
        result = []
        for op,ports in sheet['wiring']:
            trace = []
            node = sheet['machine'][op]
            while isinstance(node,list):
                p,lo,hi = node
                total['reads'] += 1
                assert total['reads'] <= 262144
                trace.append(wire(p))
                node = hi if mask & (1<<ports[p]) else lo
            out = wire(node ^ reverse) ^ reverse
            mask |= out<<(sheet['n']+len(result))
            # Three-bit trace length, two bits per port, one return bit.
            total['bits'] += 4+2*len(trace)
            result.append([trace,out])
        assert bytes(tape) == pin
        return result
    return read


def paired(costs, noise):
    def price(m):
        return dict(value=costs[m]['calls'],costs={k:costs[m][k] for k in ('calls','reads')})
    first = price('live')
    return dict(candidate=first,baseline=min(map(price,MODES[1:4]),key=lambda s:s['value']),
                signal=max(0,price('single')['value']-first['value']),
                noise=noise,valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    record = mode == 'record'
    if record:
        assert not PLAN.with_name('020.stop.json').exists()
        assert not (ROOT/'folio_pairs.json').exists()
    plan = PLAN.read_bytes()
    protocol = json.loads(plan)
    memory = {m:{} for m in MODES}
    history,events,scores,cpu = [],[],{},Counter()
    for label in protocol['holdouts']:
        rng = {m:Random(int(label[-7:])+99) for m in MODES}
        costs = {m:Counter() for m in MODES}
        noise = 0
        start = process_time()
        for index,sheet in enumerate(sheets(label)):
            cpu['setup'] += process_time()-start
            e = dict(label=label,index=index,sheet=sheet)
            for m in MODES:
                start = process_time()
                prior = memory[m] if m!='cold' else {}
                program = prior.copy()
                run = learn(sheet['n'],sheet['wiring'],program,m,rng[m],
                            meter(sheet,costs[m],int(m=='neg')))
                cpu[m] += process_time()-start
                run['program'] = program
                e[m] = run
                start = process_time()
                facts,count,times = certify(sheet,run,prior)
                assert e.setdefault('reachable',count) == count
                if m == 'live':
                    e['causal'] = causal(sheet,run,facts,times)
                cpu['verify'] += process_time()-start
                if m == 'live':
                    start = process_time()
                    history.append(transition(prior,program,'install',len(history)))
                    packet = envelope(KIND,program,history,'execute conditional programs')
                    e['pin'],e['bytes'] = digest(packet),len(packet)
                    program = open_record(packet,e['pin'],KIND)
                    assert program == facts
                    cpu['archive'] += process_time()-start
                memory[m] = program
            noise += e['live'] != e['neg']
            events.append(e)
            print(label,index,[len(e[m]['trials']) for m in MODES],flush=True)
            start = process_time()
        row = paired(costs,noise)
        scores[label] = row
        print(label,dict(costs),row,flush=True)
        if (row['baseline']['value']-row['candidate']['value'] < protocol['min_effect']
                or row['signal'] < protocol['min_signal'] or row['noise'] > protocol['max_noise']):
            print('STOP at',label,flush=True)
            break
    start = process_time()
    seal('folio.holo',packet,record)
    seal('folio_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('folio_pairs.json',pack(dict(plan_sha256=digest(plan),trials=['ordered'],rows=scores))+b'\n',record)
    cpu['seal'] += process_time()-start
    print(dict(cpu),getrusage(RUSAGE_SELF).ru_maxrss,'KiB peak')


if __name__ == '__main__':
    main(sys.argv[1])
