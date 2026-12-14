"""Find a developmental boundary, learn to predict it, and test interventions.

FRAME: bridge
CONSTRUCTION INPUTS: public signal tables, earlier reader instructions and development observations
VERIFICATION INPUTS: hidden sessions and independent solver withheld from learning
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from itertools import product,combinations
from random import Random
from probe_history import check,ident
from compose_probe import Instrument,planner,run_tree
from infer_views import direct
from trees import compile_tree
from check_costs import oracle


def raw(n,rows):
    return [[int(j in row) for row in rows] for j in range(n)]


def generate(seed):
    # Anonymous layouts and a variable number of active taps. Include the
    # empty state. No challenge class, device, label or challenge generator.
    rng = Random(seed)
    n = rng.randrange(7,17)
    total = rng.choice((1,2,2,3))
    bank = list(combinations(range(n),total))
    rng.shuffle(bank)
    take = min(len(bank),rng.randint(8,48))
    rows = [()]+bank[:take]
    t = raw(n,rows)
    rng.shuffle(t)
    deadline = (len(rows)-1).bit_length()+rng.randrange(2)
    return t,deadline


def diagnose(t,d,prior):
    # On small cases independently check exact solvability by the earlier
    # learner. A timeout is not accepted as evidence for opening the menu.
    ids = direct(prior[3],list(zip(*t)),[])[0]
    if len(set(ids))!=len(ids):
        return 'alias'
    result = compile_tree(t,d,*prior[:3])
    ref,_ = oracle(t,d)
    check(result['bill']==ref,'Development oracle')
    if ref is not None:
        return 'feasible'
    return 'capacity' if len(ids)>2**d else 'menu'


def witness(prior):
    seen = []
    rejected = []
    for n in range(4,11):
        t = raw(n,[()]+list(combinations(range(n),2)))
        d = (len(t[0])-1).bit_length()
        seen.append([n,diagnose(t,d,prior)])
        if seen[-1][1]!='menu':
            continue
        # Some primitive failures have no repair even if every legal
        # joint button were available. Demand space for both children.
        book = []
        for k in range(1,n+1):
            for word in combinations(range(n),k):
                hit = sum(any(t[i][x] for i in word) for x in range(len(t[0])))
                book.append([list(word),hit,len(t[0])-hit])
        if all(max(p,q)>2**(d-1) for word,p,q in book):
            rejected.append(dict(columns=n,table=t,deadline=d,prices=book,reason='no first split'))
            continue
        # A second study asks for more time and a third duplicates a row.
        delayed = diagnose(t,n,prior)
        alias = diagnose([c+[c[0]] for c in t],n+1,prior)
        capacity = diagnose(t,d-1,prior)
        if (delayed,alias,capacity)==('feasible','alias','capacity'):
            return dict(history=seen,rejected=rejected,table=t,d=d,more_time=delayed,
                        confounded=alias,shorter=capacity)
    raise ValueError('No reason to revise the language')


def check_paths(t,d,tree,op):
    traces = []
    for i in range(len(t[0])):
        def ask(word):
            values = [t[k][i] for k in word]
            if op==14:
                return int(any(values))
            if op==6:
                return sum(values)%2
            if op==8:
                return min(values)
            raise ValueError('Unknown physical law')
        guess,route = run_tree(tree,ask)
        check(len(route)<=d and guess in (None,i),'Invalid inference')
        traces.append(route)
    return traces


def observations():
    # Counterfactual experiments on independent calibration fixtures.
    return [(x,y,int(any((x,y)))) for x,y in product(range(2),repeat=2)]


def performance(cases,prior,code,op):
    misses,unresolved,price,work = 0,0,0,0
    for machine,d in cases:
        report = planner(machine,d,prior,code,op)['stats']
        misses += int(report['miss']>0)
        unresolved += report['miss']
        price += report['cost']+d*report['miss']
        work += report['work']
    return [misses,unresolved,price,work]


def forecast(before,after,cap):
    # Learn which features predict a payoff from opening a menu.
    # Fit empirical rates from the pre-change transcript alone.
    evidence = []
    for x,y in zip(before,after,strict=True):
        remaining = [m.bit_count() for m,d in x['stuck']]
        features = [int(x['stats']['miss']>0),min(3,len(remaining)),
                    min(3,max(remaining,default=0)),int(x['stats']['cost']>cap)]
        evidence.append([features,int(y['stats']['miss']<x['stats']['miss'])])
    # Two-way development split, choose a threshold by training accuracy.
    candidates = []
    for j,k in product(range(4),range(1,4)):
        errors = [int(int(v[j]>=k)!=label) for v,label in evidence]
        candidates.append([sum(errors[:36]),j,k,sum(errors[36:])])
    chosen = min(candidates,key=lambda x:x[:3])
    return dict(cases=evidence,rule=chosen,choices=candidates,cap=cap)


def learn(prior):
    blocked = witness(prior)
    op = prior[3][1]
    probes = observations()
    check(all((op>>(2*x+y)&1)==z for x,y,z in probes),'Old fold fails here')
    cases = [generate(486200+i) for i in range(48)]
    fit = [(Instrument(t,True),d) for t,d in cases]
    unchanged = [0,0,0,0]
    base = performance(fit[:36],prior,unchanged,op)
    scores = []
    for code in product(range(1,6),range(3),range(3),range(3)):
        scored = performance(fit[:36],prior,code,op)
        scores.append([scored,list(code)])
    best,choice = min(scores)
    check(best[:2]<base[:2],'Expansion failed')
    initial,final = [],[]
    for (t,d),(machine,_) in zip(cases,fit,strict=True):
        initial.append(planner(machine,d,prior,unchanged,op))
        trial = planner(machine,d,prior,choice,op,True)
        check_paths(t,d,trial['tree'],op)
        final.append(trial)
    model = forecast(initial,final,128)
    # Validate an observed wall before installing an edit.
    trial = planner(Instrument(blocked['table'],True),blocked['d'],prior,choice,op,True)
    check(not trial['stats']['miss'] and trial['stats']['joined'],'No remedy')
    traces = check_paths(blocked['table'],blocked['d'],trial['tree'],op)
    validation = [performance(fit[36:],prior,c,op) for c in (unchanged,choice)]
    check(validation[1][:2]<validation[0][:2],'No validation improvement')
    return dict(blocked=blocked,calibration=probes,primitive=base,scripts=sorted(scores),
                cost=sum(x[0][-1] for x in scores),program=choice,repair=trial,paths=traces,
                dev=ident(cases),validation=validation,forecast=model)
