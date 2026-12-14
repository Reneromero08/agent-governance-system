"""Induce a repair policy by intervening on the learner's own recovered vetoes.

FRAME: bridge
CONSTRUCTION INPUTS: the learner's development stream, its accepted clauses and internal deletions
VERIFICATION INPUTS: later streams with changing observations, held-out replay and rollback
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from evidence import check,ident
from merge_language import Search,specialize,complexity,clauses,legacy,permit
from future_examples import development,validate_stream


def lesions(rules):
    # Modify the actual successful program. Each unit of damage
    # comes from deleting, restricting, or relaxing a learned term.
    damaged = {}
    def submit(kind,r):
        damaged.setdefault(tuple(sorted(set(r))),kind)
    for j,c in enumerate(rules):
        rest = rules[:j]+rules[j+1:]
        submit('drop',rest)
        for k,x in enumerate(c):
            for bit in range(x.bit_length()):
                if not x>>bit&1:
                    continue
                loose = list(c)
                loose[k] ^= 1<<bit
                submit('erase',rest+(tuple(loose),))
                for other in rest:
                    submit('swap',(tuple(loose),)+tuple(list(specialize(other))[:1]))
        for narrow in specialize(c):
            submit('narrow',rest+(narrow,))
    return damaged


def study(engine,rules,restart):
    # The only target is reproducing the behavior already discovered.
    # No later stream or evaluator is used to choose a strategy.
    costs = [[[0,0,0] for _ in range(4)] for _ in range(4)]
    trials = []
    for damaged,kind in lesions(rules).items():
        symptom = engine.error(damaged)
        if symptom==0:
            continue
        outcomes = []
        for move in range(4):
            p,n,_ = restart if move==0 else engine.search(damaged,move,restart[1])
            lost = int(not p or engine.error(p)!=0)
            row = [lost,n,sum(map(complexity,p))]
            costs[symptom][move] = [a+b for a,b in zip(costs[symptom][move],row,strict=True)]
            outcomes.append(row)
        trials.append(dict(kind=kind,altered=damaged,symptom=symptom,outcomes=outcomes))
    choices = [min(range(4),key=lambda i:(row[i],i)) for row in costs]
    print('induced search',choices,'using',len(trials),'lesions',flush=True)
    return choices,dict(costs=costs,experiments=trials,charged=sum(
            row[1] for moves in costs for row in moves),emitted=choices)


def check_transfer(old,new,level):
    rows = []
    for left,right,truth in validate_stream(level):
        predicted = permit(new,left,right)
        previous = old(left,right)
        rows.append([previous,predicted,truth])
    mistakes = [sum(r[i]!=r[2] for r in rows) for i in (0,1)]
    check(mistakes[0]>mistakes[1]==0,'Unverified change')
    return dict(cases=len(rows),mistakes=mistakes,digest=ident(rows))


def learn(program,level):
    veto,router = program[10],program[11]
    observations,manual = development(level)
    engine = Search(observations,veto)
    before = program[-1] if level else None
    older = clauses(before) if before else ()
    prior = (lambda x,y:permit(before,x,y)) if before else legacy(veto,router)
    model = engine.explain(older,prior)
    check(model['twins'] and model['faults'],'No alias discovered')
    tag = int('lost_answer' in model['faults'])+2*int('wasted_message' in model['faults'])
    if before:
        check(tag==engine.error(older),'Wrong repair class')
    selected = before[8+tag] if before else 0
    implementation = engine.search(older,selected)
    proposal,paid,layers = implementation
    check(proposal and len(proposal)==2 and not engine.error(proposal),'Language failed')
    # Freeze the choice before measuring the fresh-search alternative.
    replay = engine.search((),0)
    alternatives = []
    for i in range(4):
        p,n,_ = engine.search(older,i,paid)
        alternatives.append([i,n,bool(p) and not engine.error(p)])
    if before:
        strategy,review = before[8:],None
    else:
        strategy,review = study(engine,proposal,replay)
    code = [v for term in proposal for v in term]+strategy
    checked = check_transfer(prior,code,level)
    # Make the repair account falsifiable on the next shift. For
    # each pair store the predictions before and after the edit.
    reasons = []
    for (x,y,truth) in engine.pairs.values():
        was,now = prior([x],[y]),permit(code,[x],[y])
        check(now==bool(not truth),'Program mismatch')
        if was!=now:
            reasons.append([x,y,was,now])
    first = dict(diagnosis=model,method=selected,proposed=proposal,paid=paid,
                 history=layers,improvement=reasons,checks=checked,supervisor=manual,
                 self_experiment=review,ablation=dict(restart=replay,same_budget=alternatives),
                 effect=dict(changed=len(reasons),lost=bool(tag&1),wasted=bool(tag&2)))
    print('repair',level,code,'symptom',tag,'work',paid,'restart',replay[1],
          'validation',checked['mistakes'],flush=True)
    return code,first
