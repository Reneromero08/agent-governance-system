"""Run controllers against a separate simulator of all public addresses.

FRAME: readout
OFF-FRAME: decisions are checked using synthetic readouts only
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from itertools import product,permutations,combinations
from sys import argv
from collections import Counter
from probe_history import load,check,source,emit
from public_models import templates
from paid_v3 import BOOK
from transactions import interface
import verify_suite_v3 as peer


def universe(m):
    if 'n_items' in m:
        yield (),None
        for a,b in combinations(range(m['n_items']),2):
            yield (a,b),(a,b)
    if 'n_nodes' in m:
        nodes = range(1,m['n_nodes'])
        for length in (0,1,2):
            for part in permutations(nodes,length):
                links = dict(zip((0,)+part,part))
                yield links,None
                if length==2:
                    for leaf in range(m['n_nodes']):
                        yield {**links,part[-1]:leaf},leaf
    if 'n_levels' in m:
        slots = range(m['slots_per_level'])
        for length in (0,1,2):
            for p in product(slots,repeat=length):
                data = dict(zip(enumerate((0,)+p),p))
                yield data,None
                if length==2:
                    for tok in list(slots)+[31337]:
                        yield {**data,(2,p[-1]):tok},tok


class Test:
    def __init__(self,case,label,budget,force_invalid=False):
        self.state,self.where = case
        self.label = label
        self.count = 0
        self.budget = budget
        self.received = False
        self.answer = None
        self.stopped = False
        self.force_invalid = force_invalid

    def query(self,fields):
        self.count += 1
        check(not self.stopped and self.count<=self.budget,'Invalid cost')
        kind = fields['kind']
        if kind=='pool':
            check(set(fields['items'])<=set(range(64)),'Pool domain')
            return dict(hit=any(k in fields['items'] for k in self.state))
        if kind=='hop':
            check(0<=fields['node']<16,'Node domain')
            return dict(next_node=self.state.get(fields['node'],-1))
        if kind=='probe_level':
            check(0<=fields['level']<3 and 0<=fields['slot']<8,'Slot domain')
            tok = self.state.get((fields['level'],fields['slot']),-1)
            return dict(unmasked=tok!=-1,next_slot_token=tok)
        if kind=='read_pair':
            proposed = tuple(sorted((fields['u'],fields['v'])))
        elif kind=='read_leaf':
            proposed = fields['node']
        elif kind=='read_terminal':
            proposed = fields['token']
        else:
            raise ValueError('Nonpublic action')
        ok = proposed==self.where and not self.force_invalid
        self.received |= ok
        return dict(valid=ok,class_mod3=self.label if ok else (self.label+1)%3)

    def certify(self,label):
        check(not self.stopped and self.received and label==self.label,'Bad certification')
        self.answer = label
        self.stopped = True

    def abstain(self,reason):
        check(not self.stopped,'Double close')
        self.stopped = True


def whole(mode):
    book = load('sealed.holo',BOOK)
    summary = {}
    methods = {k:interface(book,k) for k in ('primitive','balanced','revised','permuted')}
    methods['reference'] = peer.policy_exact_adaptive_planner
    for pub in templates().values():
        pop = list(universe(pub['meta']))
        cases = {}
        for name,act in methods.items():
            bills = Counter()
            count = Counter()
            for i,world in enumerate(pop):
                for y in (0,1,2):
                    obj = Test(world,y,pub['total_budget'])
                    act({**pub,'task_id':'identifiers withheld'},obj)
                    check(obj.stopped,'Unclosed')
                    if y==0:
                        bills[obj.count] += 1
                        count['spent'] += obj.count
                        if world[1] is None:
                            count['controls'] += 1
                            check(obj.answer is None,'No target')
                            count['negative_cost'] += obj.count
                        else:
                            count['positive'] += 1
                            count['solved'] += int(obj.answer is not None)
                if name=='revised':
                    obj = Test(world,1,pub['total_budget'],True)
                    act(pub,obj)
                    check(obj.stopped and obj.answer is None,'Decoy accepted')
            cases[name] = dict(totals=dict(count),bills=sorted(bills.items()))
            print(pub['family'],name,dict(count),sorted(bills.items()),flush=True)
        summary[pub['family']] = cases
    emit('support.holo',mode,dict(book=BOOK,comparisons=summary,labels=[0,1,2],
                                 decoys_rejected=True,sources=source('whole_support.py','transactions.py')))


if __name__=='__main__':
    whole(argv[1])
