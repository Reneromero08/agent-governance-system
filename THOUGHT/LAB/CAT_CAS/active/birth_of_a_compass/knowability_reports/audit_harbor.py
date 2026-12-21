"""Run a continuous recipe archive, independent deployment and overlap census.

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
"""
from collections import Counter
from time import process_time
from resource import getrusage,RUSAGE_SELF
import sys

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from harbor import learn
from harbor_relay import devices,diagram,Service
from harbor_check import (verify_device,product_check,short,direct,
                          equality,check_recipes)

KIND = 'compass.harbor.v1'


def run(record):
    assert __debug__
    cpu = Counter()
    ledger = []
    memory = dict(library=[])
    for name,d,m,law in devices():
        start = process_time()
        handles,edges,work = diagram(d,m,law)
        cpu['diagram'] += process_time()-start
        line = dict(name=name,d=d,m=m,law=law,work=work)
        ledger.append(line)
        if not edges:
            line['refused'] = 'diagram'
            continue
        line['size'] = len(edges)
        start = process_time()
        menus = Service(d,handles).offers
        labels = verify_device(d,m,law,handles,edges,menus)
        dist = short(edges,labels)
        line.update(equality=equality(edges,labels),pairs=len(dist),
                    depth=max(dist.values(),default=-1))
        if m==2:
            passed = direct(edges,labels)
            line['two'] = passed
            assert bool(passed)==bool(direct([row[::-1] for row in edges],labels))
            assert any(not overlap for _,overlap in passed)==any(
                not overlap for _,overlap in direct([row[::-1] for row in edges],labels))
        cpu['verification'] += process_time()-start
        for mode in ('live','cold'):
            start = process_time()
            service = Service(d,handles)
            program,library,events,cost = learn(edges,menus,service.read,
                                                memory['library'] if mode=='live' else [])
            trial = dict(program=program,events=events,cost=cost,
                         probes=len(service.table),loans=service.loans)
            line[mode] = trial
            cpu[mode] += process_time()-start
            if program=='cap':
                continue
            if mode=='live':
                start = process_time()
                state = dict(library=library,program=program)
                packet = envelope(KIND,state,[transition(memory,state,'project',0)],
                                  'select one pooled experiment')
                trial.update(pin=digest(packet),size=len(packet))
                memory = open_record(packet,trial['pin'],KIND)
                assert memory==state
                program = memory['program']
                cpu['packet'] += process_time()-start
            start = process_time()
            trial['visited'] = product_check(edges,labels,program)
            assert trial['visited']
            reverse = [row[::-1] for row in edges]
            assert product_check(reverse,labels,[[row[::-1] for row in program[0]],
                                                 program[1]])==trial['visited']
            trial['short_chain'] = check_recipes(edges,labels,events,dist)
            assert service.loans==cost.get('comparisons',0)
            assert (len(program[0])==1)==(not dist)
            if m==2 and len(program[0])==2:
                assert line['two']
            cpu['verification'] += process_time()-start

    raw = b''.join(pack(line)+b'\n' for line in ledger)
    seal('harbor_stream.jsonl',raw,record)
    seal('harbor.holo',packet,record)
    print(len(ledger),'devices',len(memory['library']),'recipes')
    print('CPU',cpu,'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('check','record')
    run(sys.argv[1]=='record')
