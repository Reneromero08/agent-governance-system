"""Replay acquisition, independent completions and delayed assignments.

FRAME: readout
OFF-FRAME: target-blind Boolean calibration and a withheld response
CARRIER: catalytic_tape
REPRO: python3 -B audit_panel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, necessity of feedback before the next job
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from panel import Panel,pairs,planner,square
from audit_vantage import pack,digest,transition,envelope,open_record
from audit_graft import seal
from panel_check import valid,tables,census,schedules,sparse

KIND = 'compass.panel.v1'


def reader(t):
    tape = bytearray([113])
    def read(x):
        tape[0] ^= t[x]
        v = tape[0]^113
        tape[0] ^= t[x]
        assert tape[0]==113
        return v
    return read


def learn(panel,n,t,order=None):
    keep,trace = panel.acquire(reader(t),order)
    assert tuple(keep)==valid(n,t)
    bank = dict(n=n,pairs=keep)
    packet = envelope(KIND,bank,[transition({},bank,'certify_pairs',0)],'withhold one setting')
    pin = digest(packet)
    decoded = open_record(packet,pin,KIND)
    assert decoded==bank
    return tuple(decoded['pairs']),dict(pairs=keep,trace=trace,size=len(packet),pin=pin),packet


def service(panel,keep,worlds):
    served = saved = direct = 0
    for t,ps in worlds.items():
        if not set(keep).intersection(ps):
            continue
        for h in range(8):
            read = reader(t)
            job = {x:read(x) for x in range(8) if x!=h}
            choices = panel.solve(keep,job,h)
            wait = panel.solve(pairs(3),job,h)
            copies = [t[:h]+(v,)+t[h+1:] for v in (0,1)]
            assert choices==[v for v,w in enumerate(copies)
                             if set(keep).intersection(worlds.get(w,()))]
            assert wait==[v for v,w in enumerate(copies) if w in worlds]
            assert t[h] in choices and set(choices)<=set(wait)
            if len(wait)==2:
                assert read(h)==t[h]
            if len(choices)==2:
                assert read(h)==t[h]
            served += 1
            direct += len(wait)-1
            saved += len(wait)-len(choices)
    return dict(jobs=served,saved=saved,wait=direct)


def separator(panel,n,keep):
    # Full joint job family independent of the outcome of calibration.
    # Its two completions are feasible under all pairs and only p.
    for p in pairs(n):
        t = tuple(int(x.bit_count()>=2 and x!=p) for x in range(1<<n))
        read = reader(t)
        job = {x:read(x) for x in range(1,1<<n)}
        assert list(valid(n,t))==pairs(n) and valid(n,(1,)+t[1:])==(p,)
        assert panel.solve(keep,job,0)==([0,1] if p in keep else [0])
        if p in keep:
            assert read(0)==0


def larger():
    rng = Random(281221)
    for n in (4,6,8):
        yield n,'blank',(1,)*(1<<n)
        p = rng.choice(pairs(n))
        yield n,'sparse',tuple(int(x not in (0,p)) for x in range(1<<n))
        for j in range(4):
            p = rng.choice(pairs(n))
            t = [None]*(1<<n)
            for x in range(1<<n):
                if x&p:
                    continue
                law = rng.choice([i for i in range(16) if i not in (6,9)])
                for k,y in enumerate(square(x,p)):
                    t[y] = law>>k&1
            yield n,'random'+str(j),tuple(t)


def run(record):
    cpu = {}
    start = process_time()
    def mark(phase):
        nonlocal start
        now = process_time()
        cpu[phase] = now-start
        start = now

    worlds = tables()
    panel = Panel(3)
    live,extra = census(worlds,panel)
    assert len(set(worlds.values()))==7
    mark('census')
    info = schedules(live)
    mark('all_schedules')
    print('frontier',info,'joint stops',extra,flush=True)
    small = Panel(3)
    cost,policy,states = planner(small)
    assert cost==info['optimal']
    mark('plan')
    rows = []
    groups = Counter()
    for t in worlds:
        keep,row,packet = learn(small,3,t,policy)
        groups[keep] += 1
        rows.append(row)
    assert cost==sum(len(r['trace']) for r in rows)
    assert len({r['pin'] for r in rows})==len(groups)
    mark('acquire_holo_replay')
    print('worlds',len(rows),'reads',cost,'groups',groups,'states',states,flush=True)
    services = []
    for keep,count in sorted(groups.items()):
        separator(panel,3,keep)
        services.append(dict(pairs=keep,count=count,**service(panel,keep,worlds)))
    def mean(field):
        return sum(Fraction(s[field]*s['count'],s['jobs']) for s in services)/len(rows)
    gain = mean('saved')
    print('service',services,'mean saved',gain,'wait',mean('wait'),
          'break even',Fraction(cost,len(rows))/gain if gain else None,flush=True)
    mark('jobs')
    stress = []
    for n,family,t in larger():
        a,b,c = Panel(n),Panel(n),Panel(n)
        keep,row,packet = learn(a,n,t)
        baseline,trace = b.acquire(reader(t),fixed=True)
        assert tuple(baseline)==keep
        separator(c,n,keep)
        print(n,family,len(keep),len(row['trace']),len(trace),a.tests,b.tests,flush=True)
        stress.append(dict(n=n,family=family,table=t,adaptive=row,numeric=trace,
                           face_checks=[a.tests,b.tests,c.tests]))
    mark('stress')
    # The frozen run stopped here before archive. On verification only,
    # insist on the recorded failure and retain the concrete counterexample.
    try:
        sparse(16)
    except AssertionError as exc:
        frame = exc.__traceback__.tb_next.tb_frame
        assert frame.f_code is sparse.__code__
        state = frame.f_locals
        assert state['keep']=={3} and 6 not in state['bad']
        assert state['z'].intersection((56,58,60,62))=={56,60,62}
        anchors = dict(status='failed',pairs=state['record'],keep=[3],
                       extra=sorted(set(state['ps'])-state['bad']-{3}))
        print('failed packing retained',anchors['extra'])
    else:
        raise AssertionError('frozen packing counterexample missing')
    mark('packing')
    report = dict(schedule=info,states=states,joint=extra,small=rows,jobs=services,
                  learner_checks=small.tests,stress=stress,anchors=anchors)
    seal('panel.holo',packet,record)
    seal('panel_stream.json',pack(report)+b'\n',record)
    mark('archive')
    print('cpu',cpu,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
