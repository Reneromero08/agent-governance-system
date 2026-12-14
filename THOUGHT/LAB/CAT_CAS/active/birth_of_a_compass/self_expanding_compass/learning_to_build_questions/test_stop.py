"""Compare the sealed neural cutoff with an untruncated scan on every row.

FRAME: readout
OFF-FRAME: observations are replayed independently and historical cases are labeled
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from collections import Counter
from probe_history import load,check,emit,ident,source
from compose_probe import Instrument,planner
from deploy_menu import trigger
from path_cost import Model,confirm
from stop_search import scan
from stop_banks import banks
from recover_stop import sixth,SIXTH

PAST = 'ee9b575e51b7033e613a455d27b199386f4662a3c6c533d9a284210a96c2e73d'


def replay(tree,t,d,groups):
    # A path must identify a single row or exactly the unresolved group.
    unanswered = {}
    paid = 0
    for i,row in enumerate(zip(*t,strict=True)):
        trace = ()
        node = tree
        while type(node) is list:
            taps,edges = node
            check(0<len(taps)==len(set(taps)) and min(taps)>=0 and max(taps)<len(t),'Bad taps')
            response = int(any(row[j] for j in taps))
            node = dict(edges)[response]
            trace += (response,)
        paid += len(trace)
        check(len(trace)<=d,'Excess budget')
        if node is None:
            unanswered.setdefault(trace,[]).append(i)
        else:
            check(node==i,'Unsupported address')
    check(sorted(unanswered.values())==sorted(groups),'Lost uncertainties')
    return paid


def study(programs,t,d):
    q = Instrument(t,True)
    op = programs[3][1]
    script = programs[4][:4]
    prior = programs[:4]
    results = {}
    def survey(name,s):
        result = planner(q,d,prior,s,op,True)
        groups = [[j for j in range(q.n) if m>>j&1] for m,_ in result['stuck']]
        record(name,result['tree'],groups,result['stats'])
        return result
    def record(name,tree,groups,counts):
        paid = replay(tree,t,d,groups)
        # The singleton control never increments the Counter's extension key.
        results[name] = dict(id=ident(tree),miss=sum(map(len,groups)),work=counts['work'],
                             extensions=counts.get('extensions',0),paid=paid)
    old = survey('old',script)
    full = survey('full',script[:3]+[0])
    survey('balanced',[1,1,0,2])
    survey('descending',[2]+script[1:])
    learned = scan(t,d,programs,programs[6])
    half = scan(t,d,programs,[5,3,4])
    for label,p in [('learned',learned),('half',half)]:
        record(label,p['tree'],p['open'],p['work'])
        check(results[label]['id']==results['full']['id'] and results[label]['work']<=results['full']['work'],
              'Different prefix optimum')
    # Keep the original fourth-reader dispatch and the previous solved plan.
    first = survey('singleton',[0]*4)
    _,compose = trigger(first,programs[4])
    parent = old if compose else first
    key = 'old' if compose else 'singleton'
    _,again = trigger(parent,programs[4])
    promoted = again and not learned['open']
    adopted = 'learned' if promoted else key
    tree = learned['tree'] if promoted else parent['tree']
    entry = dict(bank=ident([t,d]),n=q.n,width=q.width,d=d,price=results,previous=key,accepted=adopted,
                 incremental=results['learned']['work'] if again else 0,
                 construction=results['singleton']['work']+int(compose)*results['old']['work'],
                 flat_steps=learned['work']['flat'],alternative_groups=learned['open'])
    if results[adopted]['miss']:
        entry.update(groups=[[i for i in range(q.n) if m>>i&1] for m,_ in parent['stuck']],
                     columns=[[i for i,x in enumerate(col) if x] for col in t])
    else:
        weights = [q.n-1]+[1]*(q.n-1)
        model = Model(t,weights,d,programs,tree)
        decision = model.choose(programs[5])
        bill,signature = confirm(model,decision)
        entry.update(continued=[model.old,model.old+decision['change'],max(bill),signature])
    return entry


def summary(items):
    result = {}
    for group in ('old','balanced','descending','full','half','learned','previous','accepted'):
        metrics = Counter()
        for x in items:
            name = x[group] if group in ('previous','accepted') else group
            counts = x['price'][name]
            metrics.update(complete=int(counts['miss']==0),lost=counts['miss'],paid=counts['paid'],
                           extensions=counts['extensions'],work=counts['work'])
        result[group] = dict(metrics)
    return result


def audit(mode):
    _,programs = sixth()
    check(programs[6]==[5,4,4],'Not the proved rule')
    study_groups = {}
    for family,size,j,t,d in banks():
        x = study(programs,t,d)
        x.update(size=size,index=j)
        study_groups.setdefault(family,[]).append(x)
        if j==0:
            print(family,size,'deadline',d,'miss',x['price']['old']['miss'],
                  x['price']['learned']['miss'],flush=True)
    all_fresh = sum(study_groups.values(),[])
    sums = {k:summary(v) for k,v in study_groups.items()}
    sums['all'] = summary(all_fresh)
    print('fresh',len(all_fresh),sums['all'],flush=True)
    replayed = []
    for x in load('test5.holo',PAST)['records']:
        if x['unresolved']:
            y = study(programs,x['observations'],x['deadline'])
            check(y['price'][y['previous']]['id']==x['parent'],'Changed old tree')
            replayed.append(y)
            print('historical',y['width'],y['accepted'],y['price']['learned'],flush=True)
    emit('test6.holo',mode,dict(reader=SIXTH,summary=sums,records=study_groups,
         historical=dict(source=PAST,records=replayed),sources=source('test_stop.py','stop_banks.py',
         'recover_stop.py','stop_search.py','path_cost.py','compose_probe.py','deploy_menu.py')))


if __name__=='__main__':
    audit(argv[1])
