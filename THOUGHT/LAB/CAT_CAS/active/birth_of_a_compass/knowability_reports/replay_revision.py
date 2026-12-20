"""Physical-word control. The learner never sees segment boundaries or scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B replay_revision.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a predictive relation after acquiring new actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic register model, no hardware or learning-speed claim
"""
from collections import Counter
from itertools import permutations
from random import Random
from joint import I, build, ring
from check_joint import controls, obstruction
from check_wall import machine, effect, transpose
from wall import relation, expand
from transfer_wall import command, lessons, identify
from revise import Laws, Compass


def audit():
    totals = Counter()
    for idx,tail in enumerate(permutations(I[1:])):
        p = (0,)+tail
        b = ring(p)
        if build(b)[0] is not None or obstruction(controls(p))!=(4,336):
            continue
        ops = machine(controls(p),p)
        w,_ = expand(b)
        edges = [command(w,i,i+1) for i in range(7)]
        book = Laws({t[:3]:t[3] for t in relation(b)},[effect(ops,x)[:8] for x in edges])
        agent = Compass(book)
        rng = Random(991000+idx)
        old = lessons(b)
        # Freeze actual phase snapshots, then feed only triple and consequence.
        # A repeated exchange cancels despite touching the new interface.
        stream = []
        boundaries = []
        for macro in ('',edges[2]*2,edges[0],edges[1]+edges[0],''):
            run = effect(ops,macro)
            assert all(run[i+8]==run[i]+8 for i in I)
            boundaries.append(len(stream))
            for h in rng.sample(old,rng.randrange(48,85)):
                stream.append(tuple(run[x] for x in h))
        log = []
        for actual in stream:
            def read(i,k):
                x = actual[i]
                for _ in range(k):
                    x = b[x]
                seen = x%4
                for _ in range(k):
                    x = b.index(x)
                assert x==actual[i]
                return seen
            t = bytes(identify(read,b).values())
            q = agent.ask(t)
            i,j = [x for x in I if q & (1<<x)]
            program = command(w,i,j)
            ok = effect(ops,program)==transpose(*actual[6:])
            alarm = agent.observe(t,q,ok)
            log.append((agent.committed(),alarm))
        # Only now consult the boundaries, true operations and withheld outputs.
        assert not any(alarm for _,alarm in log[:boundaries[2]])
        totals['systems']+=1
        totals['turns']+=len(stream)
        for begin,end in zip(boundaries[2:],boundaries[3:]+[len(log)]):
            alarm_times = [i for i in range(begin,end) if log[i][1]]
            if not alarm_times:
                totals['undetected']+=1
                continue
            assert len(alarm_times)==1
            start = alarm_times[0]
            totals['alarms']+=1
            totals['stale before alarm']+=start-begin
            for i in range(start,end):
                model = log[i][0]
                if model is not None:
                    row = stream[i]
                    assert book.tables[model][bytes(row[:3])]==bytes(row)
                    totals['checked after alarm']+=1
            if log[end-1][0] is not None:
                totals['resolved']+=1
        if log[-1][0]==0:
            totals['recovered old']+=1
    print(dict(totals))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    audit()
