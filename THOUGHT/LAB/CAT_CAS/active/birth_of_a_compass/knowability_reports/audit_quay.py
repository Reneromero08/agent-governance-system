"""One persistent learner per instrument line and cold restarts on the same specimens.

FRAME: readout
OFF-FRAME: reconstructing an unknown linear response before irreversible interference
CARRIER: catalytic_tape
REPRO: python3 -B audit_quay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving future experimental access from paid responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact rational software instrument, no hardware claim
"""
from collections import Counter
from random import Random
from time import process_time
from resource import getrusage,RUSAGE_SELF
import sys

from audit_vantage import ROOT,envelope,digest,transition,open_record,pack
from audit_graft import seal
from quay import discover,control
from quay_check import lines,unit,Specimen,Proof

KIND = 'compass.quay.v1'
ARMS = ('live','cold','direct','interpolate','greedy')


def run(record):
    assert __debug__
    cpu = Counter()
    ledger = []
    wires = []
    for group,(n,g,batch) in enumerate(lines()):
        memory = {a:[] for a in ARMS}
        proof = {a:Proof() for a in ARMS}
        spent = Counter()
        for index,m in enumerate(batch):
            rng = Random(431900+100*group+index)
            target = [rng.randint(-3,3) for _ in range(n)]
            job = dict(line=group,n=n,index=index,target=target)
            for arm in ARMS:
                if arm in ('cold','direct'):
                    proof[arm] = Proof()
                    memory[arm] = []
                device = Specimen(g,m)
                start = process_time()
                result,after = discover(n,memory[arm],device.launch,device.read,arm)
                if result['status']=='solved':
                    result['command'] = control(result['model'],target)
                cpu[arm] += process_time()-start
                if arm=='live':
                    start = process_time()
                    obj = dict(equations=after)
                    packet = envelope(KIND,obj,[transition(dict(equations=memory[arm]),
                                      obj,'project',0)],'protect future launches')
                    result.update(size=len(packet),pin=digest(packet))
                    restored = open_record(packet,result['pin'],KIND)
                    assert restored==obj
                    after = restored['equations']
                    if index==7:
                        wires.append(packet)
                    cpu['archive'] += process_time()-start
                memory[arm] = after
                start = process_time()
                queries = sum(e[0]=='read' for e in device.log)
                launches = len(device.log)-queries
                spent[arm] += queries
                before = proof[arm].checks
                proof[arm].audit(g,m,device.log,result,target)
                if arm!='direct':
                    assert len(proof[arm].pivots)==len(after)
                if arm=='live':
                    assert result['status']=='solved' and spent[arm]<=n*n
                result.update(log=device.log,queries=queries,launches=launches,
                              certificates=proof[arm].checks-before,
                              rank=len(after),spent=spent[arm],within=spent[arm]<=n*n)
                job[arm] = result
                cpu['audit'] += process_time()-start
            ledger.append(job)
        changed = [r[:] for r in g]
        changed[1][0] += 1
        device = Specimen(changed,unit(n))
        outcome,_ = discover(n,memory['live'],device.launch,device.read,'live')
        ledger[-1]['drift'] = dict(status=outcome['status'],log=device.log)
    seal('quay_stream.jsonl',b''.join(pack(x)+b'\n' for x in ledger),record)
    seal('quay.holo',wires[-2],record)
    print('CPU',cpu,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['check'],['record'])
    run(sys.argv[1]=='record')
