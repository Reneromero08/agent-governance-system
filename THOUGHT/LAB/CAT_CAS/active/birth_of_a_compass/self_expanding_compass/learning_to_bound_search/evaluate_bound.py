"""Score planning work at matched limits. Independent verifier sees every row.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from collections import Counter
from time import process_time
from journal import check,emit,source,ident
from holdouts import holdouts
from trees import compile_tree,bound
from check_costs import oracle,validate,check_floors
from read_bound import reader,SECOND

CAPS = [100,200,400]


def strategies(law,code):
    return dict(greedy=(None,[0]*4),plain=(law,[0]*4),cheap=(law,[1,0,0,0]),
                ordered_cheap=(law,[1,*code[1:]]),revised=(law,code),
                analytic=(law,[3,0,0,0]),ordered_analytic=(law,[3,*code[1:]]),
                literal=([3,2,3,3],code))


def assess(prior,law,code):
    records = []
    probes = strategies(law,code)
    times = Counter()
    checks = check_floors(law,32,4)
    check(all(b['matches_closed'] for b in checks),'Bound changed')
    resources = {}
    for name,(formula,tactic) in probes.items():
        # Make warm setup explicit. For a given arity and length, the
        # derived book is identical across tables.
        resources[name] = {}
    for family,seed,t,d in holdouts():
        n = len(t[0])
        r = max(2,max(len(set(col)) for col in t))
        start = process_time()
        optimum,calls = oracle(t,d)
        times['oracle'] += process_time()-start
        equal = {}
        for i,row in enumerate(zip(*t)):
            equal.setdefault(row,[]).append(i)
        collisions = [ids for ids in equal.values() if len(ids)>1]
        check(not collisions or optimum is None,'Aliased solution')
        scores = {}
        trees = {}
        # Fixed rotation of execution order to share host conditions.
        names = list(probes)
        offset = seed%len(names)
        for name in names[offset:]+names[:offset]:
            formula,tactic = probes[name]
            ref = str((n,r))
            if ref not in resources[name]:
                bound.cache_clear()
                start = process_time()
                _,setup = bound(tactic[0],tuple(formula or ()),n,r)
                times[name+'_setup'] += process_time()-start
                resources[name][ref] = setup
            bound(tactic[0],tuple(formula or ()),n,r)
            start = process_time()
            result = compile_tree(t,d,prior,formula,tactic)
            times[name] += process_time()-start
            work = result['meter']['work']
            actual = compile_tree(t,d,prior,formula,tactic,limit=200*n)
            if work<=200*n:
                check(actual==result,'Budget altered result')
            else:
                check(actual['status']=='exhausted' and actual['tree'] is None and
                      actual['meter']['work']<=200*n,'Charged limit failed')
            lengths = validate(t,d,result)
            if name!='greedy':
                check(result['bill']==optimum,'Unsound price')
            elif lengths:
                check(optimum is not None and result['bill']>=optimum,'Contradiction')
            scores[name] = dict(meter=result['meter'],bill=result['bill'],plan=ident(result['tree']),
                                primary=actual['status'],paid_work=actual['meter']['work'])
            if name=='revised':
                trees = dict(earlier=collisions,tree=result['tree'],lengths=lengths,
                             remaining=list(range(n)) if actual['tree'] is None else [])
        for name in ('ordered_analytic','literal'):
            # The analytic version has a different setup charge.
            a,b = scores['revised'],scores[name]
            check(a['plan']==b['plan'] and a['meter']['work']==b['meter']['work'],'Different control')
        records.append(dict(family=family,seed=seed,n=n,r=r,t=t,d=d,optimal=optimum,calls=calls,
                            evidence=trees,scores=scores))
        if len(records)%12==0:
            print('verified',len(records),family,n,'CPU',round(sum(times.values()),2),flush=True)
    check(len(records)==144,'Coverage')
    print('CPU seconds for full solves',dict(times))
    return records,resources


def stats(rows):
    positive = sum(x['optimal'] is not None for x in rows)
    result = dict(total=len(rows),positive=positive,alias=sum(bool(x['evidence']['earlier']) for x in rows))
    for name in rows[0]['scores']:
        s = [x['scores'][name] for x in rows]
        work = [a['meter']['work'] for a in s]
        obj = dict(work=sum(work),primary_work=sum(a['paid_work'] for a in s),
                   masks=sum(a['meter']['mask_tests'] for a in s),
                   max_work=max(work),positive=sum(a['bill'] is not None for a in s),
                   exact_positive=sum(a['bill'] is not None and a['bill']==x['optimal']
                                      for x,a in zip(rows,s,strict=True)))
        for c in CAPS:
            subset = [x for x,k in zip(rows,work,strict=True) if k<=c*x['n']]
            solved = sum(x['optimal'] is not None and x['scores'][name]['bill']==x['optimal']
                         for x in subset)
            neg = sum(x['optimal'] is None and name!='greedy' for x in subset)
            obj[str(c)] = dict(positive=solved,infeasible=neg,finished=0 if name=='greedy' else solved+neg)
        result[name] = obj
    return result


def test(mode):
    _,prior,law,code = reader()
    data,prep = assess(prior,law,code)
    packet = emit('scale.holo',mode,dict(records=data,reader=SECOND,setup=prep,
                                         sources=source('holdouts.py','evaluate_bound.py','trees.py',
                                                        'read_bound.py','check_costs.py','SCALE.md')))
    groups = {'all':stats(data)}
    for key in ('family','n'):
        for v in sorted({x[key] for x in data}):
            groups[str(v)] = stats([x for x in data if x[key]==v])
    for label,row in groups.items():
        print(label,row['positive'],{k:v['200']['finished'] for k,v in row.items()
                                     if isinstance(v,dict)})
    p = groups['all']['plain']['200']
    q = groups['all']['revised']['200']
    passed = 5*(q['finished']-p['finished'])>=len(data) and q['positive']>=p['positive']
    emit('scale.json',mode,dict(groups=groups,passed=passed,scale=packet,
                                prep={k:sum(v.values()) for k,v in prep.items()}))


if __name__=='__main__':
    test(argv[1])
