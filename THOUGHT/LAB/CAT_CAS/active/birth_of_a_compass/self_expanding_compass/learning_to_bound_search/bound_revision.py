"""Use the first program to find overpayments and synthesize a cheaper search procedure.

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
from collections import Counter
from itertools import product
from journal import check,ident
from trees import compile_tree,floor_book
from apprentice import random_table


def development():
    for i in range(42):
        r = 2+i%3
        t = random_table(992651+i,9+(i*5)%8,7+i%5,r)
        # Include failures and narrow deadlines.
        yield t,(5,4,3)[i%3]+(i//3)%2


def revise(prior,law):
    data = list(development())
    fit = 30
    # Measure the inherited procedure. Keep a witness where a branch
    # was fully priced but lost to an already evaluated alternative.
    cases,observed,extra,example = [],{},0,None
    for i,(t,d) in enumerate(data):
        raw = compile_tree(t,d,prior,law,detail=True)
        cap = max(map(lambda col:len(set(col)),t))
        cases.append(dict(id=ident(t),d=d,bill=raw['bill'],work=raw['meter']['work']))
        if i>=fit:
            continue
        for mask,depth,bill,choice,log in raw['trace']:
            if bill is None:
                continue
            n = mask.bit_count()
            seen = observed.setdefault(cap,{})
            seen[n] = min(bill,seen.get(n,bill))
            incumbent = None
            for k,_,values,value in log:
                if value is None:
                    continue
                if incumbent is not None and value>incumbent:
                    extra += 1
                    if example is None:
                        example = dict(index=i,mask=mask,d=depth,branch=k,child_bills=values,
                                       spent=value,incumbent=incumbent)
                incumbent = min(value,incumbent) if incumbent is not None else value
    check(extra>0,'No completed losing branch, stop')
    books = []
    for r,seen in sorted(observed.items()):
        n = max(seen)
        b,edits,tests = floor_book(law,n,r,seen)
        b0,_,_ = floor_book(law,n,r)
        check(b==b0,'Abstract replay disagrees with fitted repairs')
        books.append(dict(arity=r,measured=sorted(seen.items()),tests=tests,edits=edits,
                          overcharges=[[k,v,b[k]] for k,v in sorted(seen.items()) if v>b[k]],
                          corrected=b))
    check(any(b['overcharges'] for b in books),'No falsifier for empirical prices')

    def run(code,lo,hi):
        costs = []
        for (t,d),case in zip(data[lo:hi],cases[lo:hi],strict=True):
            result = compile_tree(t,d,prior,law,code)
            check(result['bill']==case['bill'],'Unsound pruner')
            costs.append(result['meter']['work'])
        return costs

    # Both kinds use the same capacity test. The six permutations of
    # priorities, two child orders and optional partial cuts are supplied.
    fitness = []
    for code in product((1,2),range(6),range(2),range(2)):
        work = run(code,0,fit)
        fitness.append([sum(work),list(code),work])
    best,code,_ = min(fitness)
    reference = [c['work'] for c in cases]
    validate = run(code,fit,len(data))
    check(best<sum(reference[:fit]) and sum(validate)<sum(reference[fit:]),'No gain')
    return dict(cases=cases,fit=fit,reference=reference,example=example,waste=extra,
                books=books,ranking=sorted(fitness),choice=code,validation=validate,
                completions=dict(Counter('unsolved' if c['bill'] is None else 'exact' for c in cases)),
                fit_scenarios=fit*len(fitness),search_work=sum(r[0] for r in fitness),
                hypothesis='A proved floor can eliminate completed losing alternatives before descent.')
