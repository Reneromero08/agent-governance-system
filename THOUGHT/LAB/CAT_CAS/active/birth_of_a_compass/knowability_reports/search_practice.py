"""Generate practice traces and breed byte-search priorities on whole-task feedback.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_search_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a beam priority from failed self-reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from hashlib import sha256
from random import Random
import numpy as np

from byte_examples import grid,random_rows
from byte_induction import run,leaves
from search_policy import solve,FEATURES,OPS


def bank(seed):
    rng = Random(seed)
    def tree(n):
        if not n:
            return rng.choice('01abcd')
        cut = rng.randrange(n)
        return tree(cut)+tree(n-1-cut)+'-'
    x = np.vstack((grid(4),random_rows(4,16,seed)))
    blind = random_rows(4,96,seed+100)
    seen = {v.tobytes() for _,v in leaves(x)}
    scalar,targets,digests,answers = 0,[],[],[]
    for draw in range(1,2049):
        p = tree(rng.randint(4,8))
        y = run(p,x.T)
        scalar += p.count('-')*len(x)
        if len(np.unique(y))<5 or y.tobytes() in seen:
            continue
        seen.add(y.tobytes())
        truth = run(p,blind.T)
        scalar += p.count('-')*len(blind)
        targets.append(y)
        answers.append(truth)
        digests.append(sha256(y.tobytes()+truth.tobytes()).hexdigest())
        if len(targets)==20:
            break
    assert len(targets)==20
    # Closure holds blind rows and answers outside solve.
    def grade(i,code):
        return np.array_equal(run(code,blind.T),answers[i])
    return x,targets,grade,dict(draws=draw,scalar=scalar,digests=digests)


def subtree(expr,pos):
    end,need = pos,1
    while need:
        ch = expr[end]
        need += (OPS[ch].nin if ch in OPS else 0)-1
        end += 1
    return expr[pos:end]


def assess(rule,b,gen):
    x,targets,grade,meta = b
    hits,programs = [],[]
    cost = error = candidates = blind = 0
    for i,y in enumerate(targets):
        r = solve(x,y,[],rule,10,3200)
        code = r['code']
        programs.append(code)
        if code:
            blind += code.count('-')*96
            if grade(i,code):
                hits.append(i)
        cost += r['cost']
        error += r['best']
        candidates += r['candidates']
    return dict(rule=rule,gen=gen,hits=hits,programs=programs,cost=cost,blind=blind,
                error=error,candidates=candidates)


def fitness(row):
    p = row['rule']
    return -len(row['hits']),row['error'],row['cost'],len(p),p


def evolve():
    rng = Random(97003)
    train = bank(97001)
    rows = [assess('e',train,0)]
    seen = {'e'}
    def tree(depth):
        if depth==0 or (depth<3 and rng.random()<0.45):
            return rng.choice(FEATURES)
        op = rng.choice(list(OPS))
        return op+''.join(tree(depth-1) for _ in range(OPS[op].nin))
    for gen in range(1,5):
        parents = [r['rule'] for r in sorted(rows,key=fitness)[:4]]
        for _ in range(10):
            while True:
                child = tree(3)
                if gen>1:
                    parent = rng.choice(parents)
                    i = rng.randrange(len(parent))
                    if rng.randrange(2):
                        other = rng.choice(parents)
                        child = subtree(other,rng.randrange(len(other)))
                    child = parent[:i]+child+parent[i+len(subtree(parent,i)):]
                if len(child)<=15 and child not in seen:
                    break
            seen.add(child)
            rows.append(assess(child,train,gen))
    winner = min(range(len(rows)),key=lambda i:fitness(rows[i]))
    offset = rng.randrange(1,len(rows))
    return dict(slate=rows,train=train[-1],offset=offset,live=rows[winner]['rule'],
                sham=rows[(winner+offset)%len(rows)]['rule'],old='e')


def confirm(choice):
    test = bank(97002)
    scores = {a:assess(choice[a],test,5) for a in ('old','live','sham')}
    all_rows = choice['slate']+list(scores.values())
    scalar = choice['train']['scalar']+test[-1]['scalar']+sum(
        r['cost']*32+r['blind'] for r in all_rows)
    fit_hits = {r['rule']:len(r['hits']) for r in choice['slate']}
    passed = (len(choice['live'])>1 and fit_hits[choice['live']]>fit_hits['e']
              and len(scores['live']['hits'])>len(scores['old']['hits']))
    return dict(test=test[-1],scores=scores,passed=passed,scalar=scalar,
                calls=len(all_rows)*20,rank_work=sum(len(r['rule'])*r['candidates'] for r in all_rows))
