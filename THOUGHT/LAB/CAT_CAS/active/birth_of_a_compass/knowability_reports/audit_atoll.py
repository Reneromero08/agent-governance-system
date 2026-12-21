"""Frozen reconstruction, removal of proof families and exact replanning.

FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B audit_atoll.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from collections import Counter
from itertools import combinations
from resource import getrusage,RUSAGE_SELF
from time import process_time
import sys

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from atoll import Learner,inventory
from atoll_check import worlds,oracle,public,meter,direct,transfer

KIND = 'compass.atoll.v1'
PIN = '021b5ec934dce2372cc416fdafee9b01bdc95abfff42be567ca9e26fdcebba5a'


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = process_time()
    source = open_record((ROOT/'shoal.holo').read_bytes(),PIN,'compass.shoal.v1')
    prior = {}
    history,updates = [],[]
    live = Learner(source)
    totals = {}
    ledger = []
    gaps = []
    work,coldwork,clock = Counter(),Counter(),Counter()
    def execute(tag,m,d,world,expected):
        nonlocal live,prior,packet
        stats = totals.setdefault(tag,Counter())
        pairs,bank = public(world,m,d)
        assert expected==pairs
        public_cost = bank.cost.copy()
        stats['base_launches'] += public_cost['launches']
        stats['worlds'] += 1
        t = process_time()
        live.work.clear()
        labels,path,proofs = live.inspect(m,d,pairs,meter(bank))
        assert inventory(m,d,pairs,labels)==Counter(world)
        clock['live'] += process_time()-t
        stats.update(bank.cost)
        work.update(live.work)
        old = {t:int(any(set(t)<=set(s) for s in world)) for t in labels}
        assert labels==old
        stats['raw'] += len(labels)
        stats['paid'] += len(path)
        stats['extra_launches'] += len(path)*3*d**3
        stats['max_hops_in_proof'] = max(stats['max_hops_in_proof'],
                                        max((depth for _,depth in proofs.values()),default=0))
        stats.update('by_'+why for why,depth in proofs.values())
        t = process_time()
        cold = Learner(source)
        assert cold.inspect(m,d,pairs,old.__getitem__)==(labels,path,proofs)
        coldwork.update(cold.work)
        clock['cold'] += process_time()-t
        counts = {}
        t = process_time()
        for key,link,pack_on in [('single',False,False),('chain',True,False),('group',False,True)]:
            found,calls,_ = Learner(source,live.rules).inspect(m,d,pairs,old.__getitem__,
                                                         chains=link,packing=pack_on)
            assert found==labels
            counts[key] = len(calls)
            stats[key] += len(calls)
        stats['both_needed'] += int(min(counts['chain'],counts['group'])>len(path))
        if d==2:
            handmade,n = direct(m,pairs,old.__getitem__)
            assert handmade==labels and n==len(path)
            stats['hand'] += n
        clock['controls'] += process_time()-t
        if prior!=live.rules:
            t = process_time()
            history.append(transition(prior,live.rules,'challenge_local_explanations',len(history)))
            packet = envelope(KIND,live.rules,history,'anonymous placement tests')
            prior = open_record(packet,digest(packet),KIND)
            assert prior==live.rules
            live = Learner(source,open_record(packet,digest(packet),KIND))
            updates.append([len(ledger),len(packet),digest(packet)])
            clock['archive'] += process_time()-t
        ledger.append(dict(tag=tag,d=d,m=m,incidence=digest(pack(world)),path=path,
                           controls=counts,raw=len(labels),reasons=sorted(proofs.items())))
        return len(path)
    packet = None
    for d in (2,3):
        tag = 'census'+str(d)
        graphs = Counter()
        for pairs,group in worlds(5,d):
            t = process_time()
            opt = oracle(group)
            clock['oracle'] += process_time()-t
            worst = max(execute(tag,5,d,w,pairs) for w in group)
            assert worst>=opt
            if d==2:
                assert worst==opt
            graphs.update(records=1,optimal=int(worst==opt),worst_sum=worst,optimal_sum=opt)
            if worst>opt and len(gaps)<4:
                gaps.append([d,sorted(pairs),opt,worst,len(group)])
        totals[tag].update(graphs)
        print(tag,totals[tag],flush=True)
    for tag,m,d,world in transfer():
        calls = execute(tag+str(d),m,d,world,set(combinations(range(m),2)))
        print(tag,d,m,calls,ledger[-1]['controls'],flush=True)
    print('first misses',gaps,'updates',len(updates),'work',work,coldwork,flush=True)
    result = dict(plan=digest((ROOT/'ATOLL_TEST.md').read_bytes()),source=PIN,updates=updates,
                  totals=totals,work=work,cold=coldwork,examples=gaps)
    seal('atoll.holo',packet,mode=='record')
    seal('atoll_summary.json',pack(result)+b'\n',mode=='record')
    seal('atoll_stream.jsonl',b''.join(pack(r)+b'\n' for r in ledger),mode=='record')
    print('cpu',process_time()-start,clock,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
