"""Infer a plan evaluator from the lengths of executed paths and counterexamples to the older ranker.

FRAME: bridge
CONSTRUCTION INPUTS: public response columns, remaining row sets, inherited instructions and simulated development paths
VERIFICATION INPUTS: target labels, paid readouts and independent optimum withheld from program construction
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from random import Random
from collections import Counter

from journal import check
from trees import LANGUAGE,NATIVE,compile_tree,follow,predict


def random_table(seed,n,m,r):
    rng = Random(seed)
    # No challenge inputs. Generate one instrument at a time, with
    # deliberately unequal reply frequencies and sometimes dead sensors.
    table = []
    for i in range(m):
        alphabet = rng.randrange(2,r+1)
        bag = list(range(alphabet))+[0]*rng.randrange(5)
        table.append([rng.choice(bag) for _ in range(n)])
    return table


def paths(table,limit,rng,examples):
    # Execute the proposal separately for every row. The training target is
    # the number of actual unit transactions. None denotes any unfinished row.
    def sample(rows,d):
        if len(rows)==1:
            return {rows[0]:[]}
        options = [i for i,col in enumerate(table) if len({col[h] for h in rows})>1]
        if not options or not d:
            return None
        i = rng.choice(options)
        blocks = {}
        for h in rows:
            blocks.setdefault(table[i][h],[]).append(h)
        sizes = list(map(len,blocks.values()))
        results = [sample(x,d-1) for x in blocks.values()]
        def cost(answer):
            if answer is None:
                return None
            return sum(len(route) for route in answer.values())
        output = {}
        for answer in results:
            if answer is None:
                output = None
                break
            for h,route in answer.items():
                output[h] = [[i,table[i][h]]]+route
        examples.append([sizes,list(map(cost,results)),cost(output)])
        return output
    sample(list(range(len(table[0]))),limit)


def invent():
    rng = Random(797211)
    examples = []
    for j in range(112):
        n = rng.randrange(3,9)
        t = random_table(580190+j,n,7,4)
        paths(t,rng.choice((1,2,3,4)),rng,examples)
    live = list(LANGUAGE)
    changes = []
    checks = 0
    for j,(sizes,bills,actual) in enumerate(examples):
        checks += len(live)
        rest = [code for code in live if predict(code,sizes,bills)==actual]
        if len(rest)<len(live):
            changes.append([j,len(live),len(rest),next(c for c in live if c not in rest)])
        live = rest
    check(len(live)==1,'Ambiguous cost law')
    return dict(examples=examples,changes=changes,checks=checks,law=list(live[0]))


def signatures(t):
    return [sorted(Counter(col).values()) for col in t]


def witness(prior):
    # Test smallest instrument counts first. Search only development
    # tables for an obstruction every scalar ranking fails to solve.
    tested = []
    for j in range(400):
        n = 6+(j%3)
        m,d = 5,2
        table = random_table(890000+j,n,m,3)
        greedy = compile_tree(table,d,prior,detail=True)
        if greedy['bill'] is not None:
            tested.append('ready')
            continue
        # Test first-action dependence without a recursive solver.
        # For two steps a second action must separate each reply cell.
        seconds = []
        for col in table:
            replies = sorted(set(col))
            partners = []
            for y in replies:
                block = [i for i,x in enumerate(col) if x==y]
                partners.append([k for k,r in enumerate(table)
                                 if len({r[i] for i in block})==len(block)])
            seconds.append(partners)
        good = [i for i,p in enumerate(seconds) if all(p)]
        if not good:
            tested.append('depth')
            continue
        shapes = signatures(table)
        ties = [[u,v] for u in good for v in range(m) if v not in good and shapes[u]==shapes[v]]
        if not ties:
            tested.append('different')
            continue
        counts = [compile_tree(table,d,p)['bill'] for p in NATIVE]
        if any(v is not None for v in counts):
            tested.append('alternative')
            continue
        return dict(seed=890000+j,prior=list(prior),outcomes=tested,table=table,shapes=shapes,
                    seconds=seconds,ties=ties,legal=good,old=greedy,attempts=len(counts))
    raise ValueError('No obstruction found')


def first(prior):
    failure = witness(prior)
    evidence = invent()
    cost = evidence['law']
    repair = compile_tree(failure['table'],2,prior,cost,detail=True)
    check(repair['bill'] and repair['tree'][0] in failure['legal'],'No first repair')
    routes = []
    for row in range(len(failure['table'][0])):
        result,route = follow(repair['tree'],lambda i:failure['table'][i][row])
        check(result==row and len(route)<=2,'Wrong follow-up')
        routes.append(route)
    return dict(failure=failure,program=evidence,repair=repair,routes=routes)


if __name__=='__main__':
    out = first([0,1,-1,1])
    print(out['failure']['seed'],out['failure']['table'],out['failure']['legal'])
    print(out['program']['law'],len(out['program']['examples']),out['program']['changes'])
    print(out['repair']['bill'],out['repair']['tree'])
