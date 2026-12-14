"""Synthesize guards for inherited deductions from minimal two-fixture conflicts.

FRAME: bridge
CONSTRUCTION INPUTS: previous conditional deductions, synthetic events, paid action and sensor tests
VERIFICATION INPUTS: complete fixture relations and independent plan scoring after deployment
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from functools import cache
from itertools import product,combinations
from evidence import check,ident
from inference import FORMS,decode,shape


def clauses(program):
    # A deduction with the identical address does no work.
    return [(form,bit) for form,row in zip(FORMS,decode(program),strict=True)
            for bit,x in enumerate(row) if x==bit+1 and form[:2]!=form[2:]]


def positions(form):
    # An instrument is identified by both the slot and the action name.
    return tuple((j%2,x) for j,x in enumerate(form))


def cases(form,bit):
    # Two fixtures have different desired answers. Each of the four
    # sensor reports can agree or disagree on them. Repeated uses of
    # the same instrument must agree about which of these occurred.
    keys = positions(form)
    for d in product((0,1),repeat=4):
        if len(set(zip(keys,d,strict=True)))!=len(set(keys)):
            continue
        if max(d[:2])==bit and max(d[2:])!=bit:
            yield d


def passes(d,pair):
    i,j = divmod(pair,4)
    return not (d[i]==0 and d[j]==1)


def discover(program):
    log = []
    choices = []
    for form,bit in clauses(program):
        faults = list(cases(form,bit))
        keys = positions(form)
        distinct = {}
        for i,j in product(range(4),repeat=2):
            if keys[i]!=keys[j]:
                distinct.setdefault((keys[i],keys[j]),4*i+j)
        pool = sorted(distinct.values())
        costs = 0
        found = []
        for count in range(3):
            for proposed in combinations(pool,count):
                costs += 1
                if not any(all(passes(d,p) for p in proposed) for d in faults):
                    found.append(proposed)
            if found:
                break
        check(found,'More guard memory needed')
        choices.append([sum(p<<(4*i) for i,p in enumerate(candidate)) for candidate in found])
        log.append(dict(address=form,bit=bit,faults=faults,tried=costs,valid=found))
    return log,choices


def read(byte):
    return tuple(i for i in (byte&15,byte>>4) if i)


def requests(form,byte):
    keys = positions(form)
    return tuple((keys[i//4],keys[i%4]) for i in read(byte))


def catalogue(program,n):
    # Compare the cost of complete calibration for all equally short rules.
    log,options = discover(program)
    scores = []
    for candidate in product(*options):
        paid = set()
        for (form,_),byte in zip(clauses(program),candidate,strict=True):
            for (r,i),(s,j) in requests(form,byte):
                for x,y in product(range(n),repeat=2):
                    if (i==j)==(x==y):
                        paid.add((r,x,s,y))
        scores.append((len(paid),candidate))
    value,best = min(scores)
    return list(best),dict(cases=log,variants=len(scores),cost=value,price=ident(scores))


def verify(program,guards):
    check(len(guards)==len(clauses(program)),'Missing conditions')
    for (form,bit),byte in zip(clauses(program),guards,strict=True):
        for d in cases(form,bit):
            check(not all(passes(d,p) for p in read(byte)),'Surviving counterexample')


def apply_guards(n,program,guards,cap,ask,style='learned'):
    # Pay for each distinct requested functional dependence only once.
    clauses_by_type = dict(zip(clauses(program),guards,strict=True))
    needed = set()
    for (form,_),byte in clauses_by_type.items():
        for (r,i),(s,j) in requests(form,byte):
            for x,y in product(range(n),repeat=2):
                if (i==j)==(x==y):
                    needed.add((r,x,s,y))
    check(len(needed)<=cap,'Audit exhausted the budget')
    flags = {item:ask(n+item[0]*n+item[1],n+item[2]*n+item[3]) for item in sorted(needed)}
    def allow(i,j,v,a,b):
        if style=='both':
            return all(flags[r,x,1-r,x] for x in {i,j,a,b} for r in range(2))
        seq = (i,j,a,b)
        word = clauses_by_type[shape(seq),v]
        return all(flags[(k//4)%2,seq[k//4],k%2,seq[k%4]] for k in read(word))
    return allow,flags
