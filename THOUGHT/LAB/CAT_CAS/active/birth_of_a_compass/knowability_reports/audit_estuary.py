"""Charge transient probes and check distinguishability at each handoff.

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B audit_estuary.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
"""
from collections import Counter
from resource import getrusage,RUSAGE_SELF
from time import process_time
import sys

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from estuary import Compass,init,flags,move,answers,choose,abstract,expand,preference
from estuary_check import cases,meter,total,branches,values,grade,sibling,optimal

KIND = 'compass.estuary.v1'


def represented(w,r):
    return {(i%(1<<w),i>>w) for i in flags(r)}


def streak(sequence):
    best = run = 0
    for ok in sequence:
        run = run+1 if ok else 0
        best = max(best,run)
    return best


def control(w,banks,menus,method):
    work = Counter()
    r = init(w)
    for x,y,menu in zip(banks,banks[1:],menus):
        p = max(menu,key=preference) if method=='broad' else choose(w,r,menu,work)
        z = meter(w,x,y,p,work)
        r = move(w,r,p,z)
        if method=='individual':
            library = []
            plan = abstract(w,r,library,work,unary=True)
            r = expand(w,library,plan)
    out = answers(w,r,banks[-1])
    assert all((s&banks[0]).bit_count() in v for s,v in enumerate(out,1))
    work['answers'] += sum(len(v)==1 for v in out)
    return work


def natively(w,events,final):
    # A sufficient scalar when consecutive selections agree.
    carry = (final&events[-1]['p'][1]).bit_count()
    for i in reversed(range(len(events))):
        if i and events[i-1]['p'][1]!=events[i]['p'][0]:
            return None
        carry = events[i]['y']-carry
    return carry


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = process_time()
    clock = Counter()
    learner = Compass()
    totals = {}
    ledger = []
    peak = 0
    packet = None
    for j,(kind,w,banks,menus) in enumerate(cases()):
        assert j<305 and len(menus)<=64
        family = totals.setdefault(kind,{arm:Counter() for arm in
                                        ('live','broad','individual','cold','flat')})
        stats = family['live']
        stats.update(episodes=1,goals=(1<<w)-1,reference_bits=w)
        cold = Compass()
        learner.cost.clear()
        t = process_time()
        r = init(w)
        W = {(v,v) for v in range(1<<w)}
        events = []
        certificates = []
        for i,menu in enumerate(menus):
            assert represented(w,r)==W
            p = learner.ask(w,r,menu)
            clock['live'] += process_time()-t
            t = process_time()
            q = grade(w,W,menu)
            assert q==p
            clock['flat'] += process_time()-t
            t = process_time()
            y = meter(w,banks[i],banks[i+1],p,stats)
            post = move(w,r,p,y)
            fresh = learner.encode(w,post)
            clock['live'] += process_time()-t
            t = process_time()
            packet = envelope(KIND,fresh,[transition({},fresh,'encode_frontier',0)],
                              'only the relation and predicate definitions survive')
            peak = max(peak,len(packet))
            stats['bytes'] += len(packet)
            decoded = open_record(packet,digest(packet),KIND)
            # No previous packet, history metadata, menus or outcomes to ask().
            rnext = learner.restore(decoded)
            assert rnext==post
            clock['archive'] += process_time()-t
            t = process_time()
            cold_r = init(w) if i==0 else cold_r
            assert cold.ask(w,cold_r,menu)==p
            cold_packet = cold.encode(w,move(w,cold_r,p,y))
            cold_r = cold.restore(cold_packet)
            assert cold_r==rnext
            clock['cold'] += process_time()-t
            t = process_time()
            parts = branches(w,W,q)
            W = parts[y]
            assert represented(w,rnext)==W
            assert (banks[0],banks[i+1]) in W
            costs = family['flat']
            costs.update(pools=1,answers_checked=len(W),bits=(1<<(2*w)))
            cert = sibling(w,parts,y,banks[i+1],banks[0],
                           menus[i+1] if i+1<len(menus) else None)
            certificates.append(cert)
            program = decoded['program']
            size = max((m.bit_count() for m,k in program),default=0)
            stats['arity'] = max(stats['arity'],size)
            stats['bindings'] += len(program)
            events.append(dict(p=p,y=y,program=program,pin=digest(packet),
                               size=len(W),arity=size))
            r = rnext
            clock['audit'] += process_time()-t
            t = process_time()
        response = answers(w,r,banks[-1])
        assert response==values(w,W,banks[-1])
        solved = [s for s,v in enumerate(response,1) if len(v)==1]
        scalar = natively(w,events,banks[-1])
        if scalar is not None:
            assert response[events[0]['p'][0]-1]==[scalar]
            stats['scalar'] += 1
        stats.update(learner.cost)
        family['cold'].update(cold.cost)
        stats['answers'] += len(solved)
        family['flat']['answers'] += len(solved)
        family['cold']['answers'] += len(solved)
        # The other two exact controllers execute the same physical probes.
        for arm in ('cold','flat'):
            family[arm]['launches'] = stats['launches']
        counts = {}
        for s in solved:
            spans = [streak(s in h and (not need_change or h[s][2])
                            for h in certificates) for need_change in (False,True)]
            counts[s] = spans
            for key,k in zip(('essential','adaptive'),spans):
                stats[key] = max(stats[key],k)
                stats['hist_'+key+'_'+str(k)] += 1
        clock['audit'] += process_time()-t
        t = process_time()
        for arm in ('broad','individual'):
            family[arm].update(control(w,banks,menus,arm))
        clock['controls'] += process_time()-t
        ledger.append(dict(kind=kind,banks=banks,events=events,counts=counts,
                           replies=response,certificates=certificates))
    t = process_time()
    optimum,states = optimal()
    assert totals['tiny']['live']['answers']<=optimum
    clock['oracle'] += process_time()-t
    for name,family in totals.items():
        print(name,family['live'],[(a,q['answers'],q['launches']) for a,q in family.items()])
    print('optimum',optimum,states,'templates',len(learner.library),'peak packet',peak)
    report = dict(plan=digest((ROOT/'ESTUARY_TEST.md').read_bytes()),totals=totals,
                  optimum=optimum,states=states,templates=len(learner.library),peak=peak)
    seal('estuary.holo',packet,mode=='record')
    seal('estuary_summary.json',pack(report)+b'\n',mode=='record')
    seal('estuary_stream.jsonl',b''.join(pack(x)+b'\n' for x in ledger),mode=='record')
    print('cpu',process_time()-start,clock,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
