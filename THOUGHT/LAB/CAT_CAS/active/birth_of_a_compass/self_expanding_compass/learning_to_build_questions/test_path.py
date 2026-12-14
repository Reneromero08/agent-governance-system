"""Apply the sealed edit to fresh devices and audit every answer.

FRAME: readout
OFF-FRAME: the evaluator supplies fixed histogram shifts, alternate policies and independent exact minima
CARRIER: catalytic_tape
REPRO: python -B run_path.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict the cost of rewriting an inherited question tree
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from fractions import Fraction
from random import Random
from sys import argv
from probe_history import check,emit,ident,source
from deploy_menu import build
from recover_path import fifth,FIFTH
from path_cost import Model,price,play,confirm
from path_census import layouts
from path_oracle import oracle

LITERAL = [2,0,1,1,1,2,2,1]


class Matched(Model):
    def propose(self,mode,script):
        if mode=='matched':
            from itertools import islice
            yield from islice(super().propose('random',script),self.slots)
        else:
            yield from super().propose(mode,script)


def one(model,decision,w,shift):
    result,key = confirm(model,decision)
    return dict(cost=price(result,w),shift=price(result,shift),worst=max(result),tree=key,
                visited=decision['visits'],offered=decision['offers'],word=decision['query'],
                predicted_change=decision['change'])


def evaluate(t,d,hist,programs,small):
    parent = build(t,True,d,programs[:5],'revised')
    tree = parent['plan']
    account = dict(work=parent['total_work'],expanded=parent['expanded'],rows=len(t[0]),deadline=d,
                   unresolved=parent['unresolved'],population=ident([t,d,hist]),parent=ident(tree))
    if parent['unresolved']:
        # Retain the actual unresolved families. No refitting the cap or
        # dropping them from the coverage report.
        account['observations'] = t
        return account
    before = play(t,tree)
    code = programs[5]
    check(code==LITERAL,'Instruction drift')
    everything = {}
    flat = None
    for k,w in hist.items():
        shift = w[1:]+w[:1]
        m = Matched(t,w,d,programs,tree)
        check(price(before,w)==m.old,'Old model')
        chosen = m.choose(code)
        m.slots = chosen['offers']
        variants = dict(reader=one(m,chosen,w,shift))
        check(chosen==m.choose(LITERAL),'Literal mismatch')
        for kind in ('previous','all','silent','prefix','matched','random'):
            decision = m.choose(code,kind)
            variants[kind] = one(m,decision,w,shift)
        check(variants['matched']['offered']==chosen['offers'],'Different offer budget')
        unchanged = m.choose([2,1,1,1,1]+code[5:])
        check(not unchanged['query'],'Naive price should keep the old tree')
        if k=='flat':
            flat = (m,chosen)
        variants['uniform'] = one(*flat,w,shift)
        permuted = w.copy()
        Random(6749+len(w)).shuffle(permuted)
        other = Model(t,permuted,d,programs,tree)
        variants['shuffled'] = one(other,other.choose(code),w,shift)
        everything[k] = dict(mass=sum(w),old=m.old,estimates=chosen['record'],bills=variants)
    account['histograms'] = everything
    if small:
        exact = oracle(t,d,tree,hist)
        for k,run in everything.items():
            check(all(r['cost']>=exact['restricted'][k] for r in run['bills'].values()),
                  'Found plan below minimum')
        account['oracle'] = exact
    return account


def summarize(records):
    rows = [run for x in records if 'histograms' in x for run in x['histograms'].values()]
    if not rows:
        return {}
    report = {}
    for k in rows[0]['bills']:
        bills = [row['bills'][k] for row in rows]
        def mean(field):
            return str(sum(Fraction(b[field],r['mass']) for b,r in zip(bills,rows,strict=True))/len(rows))
        report[k] = dict(cost=mean('cost'),shift=mean('shift'),
                         wins=sum(b['cost']<r['old'] for b,r in zip(bills,rows,strict=True)),
                         losses=sum(b['cost']>r['old'] for b,r in zip(bills,rows,strict=True)),
                         visits=sum(b['visited'] for b in bills),offers=sum(b['offered'] for b in bills))
    return report


def audit(mode):
    _,programs = fifth()
    records = []
    for label,n,t,d,hist in layouts():
        x = evaluate(t,d,hist,programs,label=='exact')
        x.update(family=label,width=n)
        records.append(x)
        print(label,n,x['rows'],'unresolved',sum(map(len,x['unresolved'])),
              [(k,r['old']-r['bills']['reader']['cost']) for k,r in x.get('histograms',{}).items()],flush=True)
    groups = {kind:summarize([x for x in records if x['family'] in kinds]) for kind,kinds in
              [('pairs',['pairs']),('arcs',['arcs']),('large',['arcs','pairs']),('small',['exact'])]}
    for g in ('large','small'):
        print(g,[(k,round(float(Fraction(x['cost'])),6),x['wins'],x['losses'])
                 for k,x in groups[g].items()],flush=True)
    emit('test5.holo',mode,dict(reader=FIFTH,records=records,groups=groups,
         source=source('path_census.py','path_oracle.py','test_path.py','recover_path.py','path_cost.py',
                       'deploy_menu.py','compose_probe.py','probe_history.py')))


if __name__=='__main__':
    audit(argv[1])
