"""Run one continuous word bank on unfamiliar devices and restore each packet.

FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim
"""
from collections import Counter
from time import process_time
from resource import getrusage,RUSAGE_SELF
import sys
from audit_vantage import pack,envelope,digest,open_record,transition
from audit_graft import seal
from weir import learn
from weir_check import stream,Device,verify

KIND = 'compass.weir.v1'
ARMS = ('live','cold','direct')


def run(record):
    assert __debug__
    start = process_time()
    cpu = Counter()
    ledger = []
    previous = dict(words=[])
    totals = {a:Counter() for a in ARMS}
    sample = None
    for j,(kind,route,m) in enumerate(stream()):
        job = dict(index=j,kind=kind,route=route,width=len(m[0]))
        for arm in ARMS:
            device = Device(m)
            t = process_time()
            result = learn([] if arm=='cold' else previous['words'],device.measure,arm)
            cpu[arm] += process_time()-t
            if arm=='live':
                t = process_time()
                obj = dict(words=result['words'],orth=result['orth'],energy=result['energy'])
                data = envelope(KIND,obj,[transition(previous,obj,'project',0)],
                                'cancel a reachable disturbance')
                pin = digest(data)
                installed = open_record(data,pin,KIND)
                assert installed==obj
                result.update(installed)
                result.update(size=len(data),pin=pin)
                if kind=='line' and len(route)==48:
                    sample = data
                cpu['wire'] += process_time()-t
            result.update(log=device.log,reads=len(device.log),
                          pulses=sum(len(w) for w,z in device.log))
            t = process_time()
            cert = verify(m,result,kind=='leak')
            cpu['check'] += process_time()-t
            result.update(cert)
            job[arm] = result
            if kind!='leak':
                totals[arm].update(reads=result['reads'],pulses=result['pulses'],
                                   passed=int(cert['passed']),log=len(pack(device.log)))
        previous = installed
        ledger.append(job)
        if j>=36 and arm=='direct':
            print(j,kind,job['live']['rank'],job['live']['reads'],
                  job['live']['passed'],round(process_time()-start,2),flush=True)
    assert sample and len(ledger)==58
    seal('weir_stream.jsonl',b''.join(pack(x)+b'\n' for x in ledger),record)
    seal('weir.holo',sample,record)
    print(totals)
    print(cpu,'total',process_time()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
