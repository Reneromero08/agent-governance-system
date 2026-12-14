"""Let the next update depend on where the last update still fails.

FRAME: bridge
CONSTRUCTION INPUTS: public incidence tables, budgets and inherited instructions
VERIFICATION INPUTS: independent row execution and historical tests outside fitting
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from collections import Counter
from itertools import product
from random import Random
from archive import check,ident
from register import BASE,Search,choose,export,language,lost,spend
from stop_search import scan

REACH = (0,1,255)


def device(seed):
    # Sparse through dense, no historical generator or scoring receipt.
    rng = Random(seed)
    n = rng.choice((8,12,14,15,16,16,16,24,30,31,32,32,32,32,32))
    d = (n-1).bit_length()
    width = rng.randint(max(d+1,n//3),n+2)
    density = rng.choice((1,2,3,4))
    rows = {0}
    while len(rows)<n:
        span = min(width,rng.randint(1,1+density))
        rows.add(sum(1<<j for j in rng.sample(range(width),span)))
    ids = sorted(rows)
    rng.shuffle(ids)
    return [[(x>>j)&1 for x in ids] for j in range(width)],d


def population(prior,seed,count):
    return [Search(*device(seed+i),prior) for i in range(count)]


def verified_base(devices):
    # Check observational equivalence of the new interpreter with no edits.
    work = 0
    for s in devices:
        (tree,miss),log = s.run()
        old = scan(s.t,s.d,s.prior,s.prior[6])
        check(ident(old['tree'])==ident(export(tree)) and
              set(lost((tree,miss)))==set(sum(old['open'],[])),'Base changed')
        work += log['units']
    return work


def failures(devices,edits):
    seen = []
    cost = 0
    for i,s in enumerate(devices):
        result,meter = s.run(edits)
        cost += meter['units']
        if result[1]:
            seen.append((i,s,result,s.broken(result)))
    return seen,cost


def totals(banks):
    return [len(banks),sum(x[2][1].bit_count() for x in banks)]


def trace(s,m,d,program):
    record = []
    new = choose(s.actions(m),m.bit_count(),d,s.prior,program,Counter(),record)
    return dict(mask=m,d=d,events=record,answer=new)


def inventory(active,restricted=False):
    # Rehearse a prospective program only at the first locally impossible
    # cuts in the current tree. Record other cuts when modeling ancestors.
    observed = []
    for i,s,(tree,miss),cuts in active:
        for m,r in cuts:
            observed.append((i,s,m,r,s.actions(m)))
    candidates = []
    work = Counter()
    for code in language():
        if restricted and code[1]:
            continue
        hits = []
        covered = 0
        for i,s,m,r,actions in observed:
            trial = choose(actions,m.bit_count(),r,s.prior,code,work)
            if trial is None:
                hits.append(0)
                continue
            h = trial[1].bit_count()
            success = max(h,m.bit_count()-h)<=1<<(r-1)
            hits.append(trial[1] if success else 0)
            covered += success
        candidates.append((-covered,code,tuple(hits)))
    # Different output partitions, including those with the same score.
    # Also retain a representative of each memory operation and order.
    unique = {}
    reps = {}
    for neg,code,pattern in sorted(candidates):
        unique.setdefault(pattern,code)
        reps.setdefault(code[:2],code)
    shortlist = sorted(set(list(unique.values())[:16]+list(reps.values())))
    return shortlist,dict(obligations=len(observed),predictions=len(candidates),
                          distinct=len(unique),best=-min(candidates)[0],visits=spend(work),
                          chosen=shortlist,book=ident(candidates))


def outcome(active,edits,rule,keep=False):
    failed = unresolved = cost = 0
    changes = []
    causes = Counter()
    for i,s,before,cuts in active:
        new,meter = s.run([*edits,rule])
        check(not new[1]&~before[1],'Regression')
        cost += meter['units']
        failed += bool(new[1])
        unresolved += new[1].bit_count()
        if keep:
            can = False
            for m,d in cuts:
                entry = trace(s,m,d,rule[:4])['answer']
                if entry:
                    z = entry[1].bit_count()
                    can |= max(z,m.bit_count()-z)<=1<<(d-1)
            improves = before[1]!=new[1]
            causes['predicted_'+str(int(can))+'_improved_'+str(int(improves))] += 1
            if improves:
                changes.append([i,lost(before),lost(new),ident(export(new[0]))])
    return [failed,unresolved,cost],changes,dict(causes)


def fit(devices,edits,restricted=False):
    active,initial_cost = failures(devices,edits)
    if not active:
        return None
    short,info = inventory(active,restricted)
    scores = []
    for code,back in product(short,REACH):
        rule = list(code)+[back]
        metrics = outcome(active,edits,rule)[0]
        scores.append([metrics,rule])
    best,proposal = min(scores)
    _,changes,model = outcome(active,edits,proposal,True)
    example = None
    if changes:
        i = changes[0][0]
        _,s,before,cuts = next(x for x in active if x[0]==i)
        after,_ = s.run([*edits,proposal])
        example = dict(index=i,columns=s.t,deadline=s.d,old=export(before[0]),new=export(after[0]),
                       traces=[[trace(s,m,d,BASE),trace(s,m,d,proposal[:4])] for m,d in cuts])
    # Current families and proposed changes are reconstructible from the seed.
    return dict(before=totals(active),best=best,code=proposal,changes=changes,
                empirical=model,local=info,evaluations=sorted(scores),
                initial_work=initial_cost,replay_work=sum(k[0][2] for k in scores),example=example,
                survivors=[[i,s.d,lost(state),cuts] for i,s,state,cuts in active])


def cycle(prior,restricted=False,inherit=None):
    # An improvement consumes at least one previously unresolved development
    # row. A failed validation is terminal for this fit, never an instruction
    # to select another program using the validation outcomes.
    fit_cases = population(prior,621570,96)
    edits,history = [],[]
    base = verified_base(fit_cases)
    while True:
        result = fit(fit_cases,edits,restricted)
        if result is None:
            reason = 'all development devices complete'
            break
        history.append(result)
        print('order only' if restricted else 'memory',len(history),
              result['before'],result['best'],result['code'],result['local']['best'],
              'of',result['local']['obligations'],result['empirical'],flush=True)
        if result['best'][:2]>=result['before']:
            reason = 'no development improvement'
            break
        valid = population(prior,930000+len(history)*1000,64)
        previous,bill = failures(valid,edits)
        scores,improved,model = outcome(previous,edits,result['code'],True)
        result['validation'] = dict(before=totals(previous),after=scores,changes=improved,
                                    initial=bill,model=model,pin=ident([[s.t,s.d] for s in valid]))
        print('validation',totals(previous),scores,model,flush=True)
        if scores[:2]>=totals(previous):
            reason = 'no fresh validation improvement'
            break
        if inherit is None:
            edits.append(result['code'])
        else:
            # The next round must use instructions read back from a new
            # instance. Literal codes serve only as an integrity check.
            read = inherit(edits,result)
            check(read==edits+[result['code']],'Incomplete inheritance')
            edits = read
    remaining,_ = failures(fit_cases,edits)
    return dict(edits=edits,history=history,reason=reason,legacy_work=base,
                final=totals(remaining),pop=ident([[s.t,s.d] for s in fit_cases]),
                open=[dict(index=i,t=s.t,d=s.d,groups=lost(p),tree=export(p[0]),cuts=cuts)
                      for i,s,p,cuts in remaining])
