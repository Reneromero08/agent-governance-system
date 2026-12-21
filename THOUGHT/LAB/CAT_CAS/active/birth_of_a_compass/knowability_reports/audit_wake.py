"""Replay one continuous archive across new plants and score alternate interventions.

FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim
"""
from collections import Counter
from fractions import Fraction as Q
from random import Random
from time import process_time
from resource import getrusage,RUSAGE_SELF
import sys

from audit_vantage import ROOT,envelope,digest,transition,open_record,pack
from audit_graft import seal
from wake import learn,steer,step
from wake_check import Plant,devices,audit,rank_on,move
from wake_twins import census

KIND = 'compass.wake.v1'


def dump(machine):
    return {k:list(map(str,v)) if isinstance(v,list) else str(v) for k,v in machine.items()}


def load(wire):
    return {k:list(map(Q,v)) if isinstance(v,list) else Q(v) for k,v in wire.items()}


def negative():
    plant = ([[0,1],[0,0]],[0,1],[1,0],[0,0])
    device = Plant(plant)
    machine,_,trace = learn(1,device.start,device.advance,[],'live')
    _,prediction = step(machine,machine['start'],0)
    actual = device.advance(0)
    assert prediction!=actual
    return [trace,str(prediction),actual]


def run(record):
    assert __debug__
    cpu = Counter()
    ledger = []
    prior = dict(library=[])
    earned = {}
    for i,(d,name,plant) in enumerate(devices()):
        case = dict(d=d,name=name,n=len(plant[0]))
        ledger.append(case)
        for mode in ('live','cold','direct','fixed'):
            start = process_time()
            device = Plant(plant)
            machine,library,trace = learn(d,device.start,device.advance,
                                        prior['library'] if mode=='live' else [],mode)
            cpu[mode] += process_time()-start
            case[mode] = trace
            trace.update(sensor_bytes=device.bytes,machine=dump(machine))
            if mode=='live':
                start = process_time()
                state = dict(library=library,machine=trace['machine'])
                packet = envelope(KIND,state,[transition(prior,state,'project',0)],
                                  'predict and steer without new observations')
                trace.update(size=len(packet),pin=digest(packet))
                prior = open_record(packet,trace['pin'],KIND)
                assert prior==state
                machine = load(prior['machine'])
                cpu['archive'] += process_time()-start
            start = process_time()
            rng = Random(421600+i)
            targets = [rng.randint(-5,5) for _ in range(6)]
            lead,commands = steer(machine,targets)
            cpu[mode] += process_time()-start
            trace.update(lead=lead,commands=list(map(str,commands)),targets=targets)
            start = process_time()
            trace['joint'] = audit(plant,d,trace,machine,lead,commands,targets)
            assert rank_on(plant,d,trace['inputs'])==trace['rank']
            if mode!='fixed':
                assert len(trace['inputs'])==d-1+trace['rank']
            cpu['audit'] += process_time()-start
        if name=='delay':
            earned[d] = case['live']['inputs']
        case['replay_rank'] = rank_on(plant,d,earned[d])
        case['changed'] = sum(a!=available[0] for _,available,a in case['live']['choices'])
        assert len({case[k]['lead'] for k in ('live','cold','direct','fixed')})==1
    start = process_time()
    limits = dict(twins=census(earned),wrong_order=negative())
    cpu['twins'] += process_time()-start
    seal('wake_stream.jsonl',b''.join(pack(x)+b'\n' for x in ledger),record)
    seal('wake_limits.json',pack(limits)+b'\n',record)
    seal('wake.holo',packet,record)
    print('CPU',cpu,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['check'],['record'])
    run(sys.argv[1]=='record')
