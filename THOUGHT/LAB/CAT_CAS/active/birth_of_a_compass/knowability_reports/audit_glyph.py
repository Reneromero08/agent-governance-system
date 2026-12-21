"""Charge all arms from an empty cache and restore the executable before use.

FRAME: readout
OFF-FRAME: prediction on an opaque strict text decoding service
CARRIER: catalytic_tape
REPRO: python3 -B audit_glyph.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating reusable tests from paid corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model, no hardware claim
"""
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from glyph import Learner
from glyph_check import LETTERS,prepare,accept,reference,product,answer,ancestry
from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal

KIND = 'compass.glyph.v1'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/021.plan.json'


class Wire:
    def __init__(self,routes,invert):
        self.routes = routes
        self.invert = invert
        self.tape = bytearray([71])
        self.calls = self.size = 0

    def __call__(self,w):
        self.calls += 1
        self.size += len(w)
        assert self.calls<=100000 and self.size<=2000000
        raw = accept(self.routes,w)^self.invert
        self.tape[0] ^= raw
        value = self.tape[0]^71^self.invert
        self.tape[0] ^= raw
        assert self.tape[0]==71
        return value


def bits(values):
    assert len(values)%8==0 and set(values)<={0,1}
    return bytes(sum(b<<j for j,b in enumerate(values[i:i+8]))
                 for i in range(0,len(values),8)).hex()


def trial(mode,flip,routes,traffic,deploy,ref,cpu):
    start = process_time()
    wire = Wire(routes,flip)
    agent = Learner(LETTERS,mode,wire)
    training,truth,errors = [],[],[]
    for i,w in enumerate(traffic):
        pred = agent.forecast(w)
        y = wire(w)
        if pred!=y:
            errors.append(i)
        agent.observe(i,w,y,pred!=y)
        training.append(pred)
        truth.append(y)
    assert wire.calls==len(traffic)+len(agent.extras)
    machine = agent.machine()
    cpu['live'] = process_time()-start
    start = process_time()
    bank = dict(alphabet=LETTERS.hex(),machine=machine)
    raw = envelope(KIND,bank,[transition({},bank,'compile_suffix_tests',0)],
                   'predict byte string acceptance')
    pin = digest(raw)
    decoded = open_record(raw,pin,KIND)
    assert decoded==bank
    deployed = decoded['machine']
    cpu['holo'] = process_time()-start
    start = process_time()
    forecasts = [agent.cache[w] if w in agent.cache else answer(deployed,w) for w in deploy]
    cpu['deploy'] = process_time()-start
    start = process_time()
    future = [accept(routes,w) for w in deploy]
    assert all(y==answer(ref,w) for y,w in zip(truth+future,traffic+deploy))
    assert all(y==answer(ref,bytes.fromhex(w)) for _,w,y in agent.extras)
    outside = sum(y!=pred for y,pred in zip(future,forecasts))
    raw_errors = [sum(y!=answer(deployed,w) for y,w in zip(labels,words))
                  for labels,words in ((truth,traffic),(future,deploy))]
    cert = product(ref,deployed)
    if cert['first'] is not None:
        w = bytes.fromhex(cert['first'])
        assert accept(routes,w)!=answer(deployed,w)
    lineage = ancestry(ref,agent.events)
    assert len(agent.reps)<=len(ref['outputs'])
    summary = dict(errors=len(errors),extras=len(agent.extras),outside=outside,raw=raw_errors,
                   score=wire.calls+len(errors)+outside,calls=wire.calls,bytes=wire.size,
                   states=len(agent.reps),links=max((a['links'] for a in lineage),default=0),
                   lookups=agent.lookups,cache=len(agent.cache),cache_bytes=sum(map(len,agent.cache)),
                   packet=len(raw),product=cert)
    row = dict(summary=summary,pin=pin,machine=machine,events=agent.events,lineage=lineage,
               queries=agent.extras,forecasts=bits(training),offline=bits(forecasts))
    cpu['check'] = process_time()-start
    return row,raw,bits(truth),bits(future)


def run(record):
    start = process_time()
    routes,traffic,deploy = prepare()
    states,ref = reference(routes)
    print('reference',states,len(ref['outputs']),flush=True)
    cpu = dict(setup=process_time()-start)
    rows = {}
    for mode in ('pull','twin','direct','passive','literal','eager'):
        cpu[mode] = {}
        row,raw,live,held = trial('pull' if mode=='twin' else mode,int(mode=='twin'),
                                  routes,traffic,deploy,ref,cpu[mode])
        if mode=='pull':
            packet = raw
            truth = [live,held]
        assert truth==[live,held]
        rows[mode] = row
        print(mode,row['summary'],flush=True)
    start = process_time()
    stats = {k:v['summary'] for k,v in rows.items()}
    best = min(('literal','passive','eager','direct'),key=lambda k:stats[k]['score'])
    assert rows['twin']==rows['pull']
    def arm(name):
        r = stats[name]
        return dict(value=r['score'],costs=dict(calls=r['calls'],bytes=r['bytes']))
    case = dict(candidate=arm('pull'),baseline=arm(best),valid=True,noise=0,uncertainty=0,
                signal=max(0,stats['direct']['score']-stats['pull']['score']))
    gate = dict(plan_sha256=digest(PLAN.read_bytes()),trials=['once'],rows=dict(mixed291221=case))
    report = dict(routes=list(routes.values()),states=states,reference=ref,truth=truth,
                  messages=digest(pack([w.hex() for w in traffic+deploy])),rows=rows,best=best)
    seal('glyph.holo',packet,record)
    seal('glyph_stream.json',pack(report)+b'\n',record)
    seal('glyph_pairs.json',pack(gate)+b'\n',record)
    cpu['archive'] = process_time()-start
    print('cpu',cpu,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
