"""Check the complete version space, causal replacements and transfer.

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B audit_thatch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from time import process_time
from resource import getrusage,RUSAGE_SELF
import sys

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from audit_graft import seal
from thatch import graphs,color,run,search
from thatch_check import transfer,check,rank

KIND = 'compass.thatch.v1'


class Store:
    def __init__(self):
        self.state = {}
        self.history = []
        self.sizes = []

    def save(self,pool,event):
        after = dict(pool=pool,last=event)
        self.history.append(transition(self.state,after,'eliminate_failed_rules',len(self.history)))
        packet = envelope(KIND,after,self.history,'predeployment encoder')
        self.state = open_record(packet,digest(packet),KIND)
        assert pack(after)==pack(self.state)
        self.packet = packet
        self.sizes.append(len(packet))
        return [tuple(p) for p in self.state['pool']]


def omission(events,school):
    records = []
    longest = chain = 0
    for e in events:
        reduced = [(r,k) for r,k in school if r!=e['rows']]
        pool,history,cost = search(reduced)
        assert pool
        flaw,trace,labels = run(pool[0],e['rows'],e['limit'],Counter())
        assert check(e['rows'],labels)==(flaw is None)
        chain = chain+1 if flaw else 0
        longest = max(longest,chain)
        records.append(dict(omitted=e['rows'],selected=pool[0],changes=len(history),
                            cost=cost,flaw=flaw,trace=trace))
    return dict(longest=longest,records=records)


def all_fits(pool,school):
    bill = Counter()
    fits = []
    partitions = {}
    for p in pool:
        outputs = []
        for rows,k in school:
            flaw,_,labels = run(p,rows,k,bill)
            if not check(rows,labels):
                assert flaw
                break
            assert flaw is None
            relabel = {}
            outputs.append(tuple(relabel.setdefault(c,len(relabel)) for c in labels))
        else:
            fits.append(p)
            partitions.setdefault(tuple(outputs),[]).append(p)
    if pool:
        assert fits[0]==pool[0]
    return dict(cost=dict(bill),fits=fits,partitions=list(partitions.values()))


def outside(program):
    bill = Counter()
    counts = Counter()
    first = {}
    for r in graphs(False):
        k = (color(r)-1).bit_length()
        flaw,trace,labels = run(program,r,k,bill)
        assert check(r,labels)==(flaw is None)
        if not flaw:
            assert len(trace)==k
        for key,v in [('learner',not flaw),('direct',max(rank(r)).bit_length()<=k)]:
            counts[key+'_'+str(len(r))+'_'+str(v)] += 1
            if not v:
                first.setdefault(key,dict(rows=r,budget=k))
        counts['all'] += 1
    assert counts['all']<=1100
    return dict(first=first,counts=counts,cost=bill)


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = process_time()
    store = Store()
    school = [(r,(color(r)-1).bit_length()) for r in graphs(True)]
    assert len(school)<=1100 and all(max(rank(r)).bit_length()==k for r,k in school)
    pool,events,cost = search(school,save=store.save)
    assert events and events[0]['before']==24576
    print('school',len(school),cost,store.sizes,flush=True)
    for e in events:
        print(e,flush=True)
    print('synthesis CPU',process_time()-start,flush=True)
    results = dict(plan=digest((ROOT/'THATCH_TEST.md').read_bytes()),school=len(school),
                   cost=cost,events=events,archive=store.sizes,controls={})
    for name,keep in [('one',lambda p:not p[1]),('fixed',lambda p:p[4]==15),
                      ('both',lambda p:p[0]==2)]:
        q,h,b = search(school,keep)
        results['controls'][name] = dict(first=q[:1],cost=b,events=h)
        print(name,q[:1],len(h),b,flush=True)
    if pool:
        results['omission'] = omission(events,school)
        print('omission',results['omission'],flush=True)
        results['versions'] = v = all_fits(pool,school)
        print('fits',len(v['fits']),list(map(len,v['partitions']))[:16],v['cost'],flush=True)
        t = process_time()
        panel = transfer(pool[0])
        print('transfer',panel['totals'],'CPU',process_time()-t,flush=True)
        results['totals'] = panel['totals']
        results['tickets'] = panel['trace'][-10:]
        results['trace_hash'] = digest(pack(panel['trace']))
        results['outside'] = outside(pool[0])
        print('unclosed',results['outside'],flush=True)
    seal('thatch.holo',store.packet,mode=='record')
    seal('thatch_stream.json',pack(results)+b'\n',mode=='record')
    print('CPU',process_time()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
