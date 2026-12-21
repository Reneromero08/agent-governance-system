"""Persistent decisions, equal-information controls and semantic deletion.

FRAME: readout
OFF-FRAME: counting hidden stations through path coincidences
CARRIER: catalytic_tape
REPRO: python3 -B audit_shoal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, operating on a learned geometry of possible measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from resource import getrusage,RUSAGE_SELF
from time import process_time
import sys

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from shoal import Observer
from shoal_check import jobs,truth,direct,PathBank,witness,alternate,contacts

KIND = 'compass.shoal.v1'
GOALS = dict(union=lambda x:1,two=lambda x:int(x.bit_count()==2),
             odd=lambda x:x.bit_count()%2)


def main(mode):
    assert __debug__ and mode in ('record','check')
    clock = Counter()
    start = process_time()
    learner = Observer()
    previous = {}
    history = []
    ledger = []
    updates = []
    totals = {}
    cold_total = Counter()
    live_total = Counter()
    for i,(group,name,rows) in enumerate(jobs()):
        assert i<4096
        m,d = len(rows),len(rows[0])
        stats = totals.setdefault(group,Counter())
        target = GOALS[name]
        bank = PathBank(rows)
        learner.cost.clear()
        t = process_time()
        answer,log,left = learner.decide(m,d,name,target,bank.read)
        clock['live'] += process_time()-t
        work = dict(learner.cost)
        live_total.update(work)
        assert not left
        purchased = {s:y for s,l,h,y,c in log if c}
        actual = truth(rows)
        assert answer==sum(v*target(s) for s,v in actual.items())
        assert all(contacts(rows,s)==y for s,l,h,y,c in log)
        t = process_time()
        alt,reads,bounds,complete = direct(rows,name)
        clock['direct'] += process_time()-t
        assert answer==alt and purchased==reads
        assert all((l,h)==bounds[s] for s,l,h,y,c in log)
        cold = Observer()
        def replay(s,recipe):
            return purchased[s]
        t = process_time()
        assert cold.decide(m,d,name,target,replay)==(answer,log,left)
        clock['cold'] += process_time()-t
        cold_total.update(cold.cost)
        t = process_time()
        other = Observer(learner.state)
        rev,reverse,_ = other.decide(m,d,name,target,replay,reverse=True)
        assert rev==answer and {s:y for s,l,h,y,c in reverse if c}==reads
        limited,_,unanswered = other.decide(m,d,name,target,replay,cap=2)
        assert limited in (None,answer)
        clock['controls'] += process_time()-t
        # A different decision without changing any of the other sensors.
        required = []
        for s in reads:
            for sign in (-1,1):
                shifted = alternate(actual,s,sign)
                if shifted and sum(v*target(x) for x,v in shifted.items())!=answer:
                    required.append([s,sign])
                    break
        a = list(purchased)
        b = [s for s,l,h,y,c in reverse if c]
        peak = max([s.bit_count() for s in a],default=1)
        stats.update(bank.cost)
        stats.update(jobs=1,full=complete,pair_refused=int(limited is None),
                     forced=len(required),changed=int(a!=b),deductions=len(log)-len(a),
                     no_new_rule=int(not work.get('new_projectors')))
        stats['peak'] = max(stats['peak'],peak)
        ledger.append(dict(group=group,goal=name,m=m,d=d,paths=digest(pack(rows)),
                           answer=answer,log=log,reverse=b,unresolved=unanswered,
                           required=required,cost=dict(bank.cost),work=work))
        if learner.state!=previous:
            t = process_time()
            history.append(transition(previous,learner.state,'induce_contact_programs',len(history)))
            packet = envelope(KIND,learner.state,history,'only aggregate matches cross')
            previous = open_record(packet,digest(packet),KIND)
            assert previous==learner.state
            learner = Observer(open_record(packet,digest(packet),KIND))
            updates.append([i,len(packet),digest(packet)])
            clock['archive'] += process_time()-t
        if i<2:
            print(ledger[-1],flush=True)
    print('totals',totals,flush=True)
    print('updates',len(updates),'live',live_total,'cold',cold_total,flush=True)
    evidence = dict(plan=digest((ROOT/'SHOAL_TEST.md').read_bytes()),updates=updates,
                    live=live_total,cold=cold_total,totals=totals,witness=witness(),
                    records=len(ledger))
    seal('shoal.holo',packet,mode=='record')
    seal('shoal_stream.jsonl',b''.join(pack(x)+b'\n' for x in ledger),mode=='record')
    seal('shoal_summary.json',pack(evidence)+b'\n',mode=='record')
    print('CPU',process_time()-start,clock,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
