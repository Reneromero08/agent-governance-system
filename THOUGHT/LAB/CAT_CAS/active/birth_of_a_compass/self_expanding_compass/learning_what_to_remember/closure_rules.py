"""Synthesize a compact representation of outcomes of virtual observations.

FRAME: bridge
CONSTRUCTION INPUTS: virtual answers from inherited neural sensor tables
VERIFICATION INPUTS: independent possible-family checker, measured traces after fit
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from itertools import combinations,product
from evidence import check
from merge_language import permit
from sensor_program import predicted,indices


def proposal(code,n,log):
    fold,zero,one,_ = code
    full = (1<<n)-1
    value = full if fold==0 else 0
    for q,x in log:
        term = (q,q^full,0,full)[one if x else zero]
        value = (term&value,term|value,term^value,term)[fold]
    return value


def mutations(top,kind):
    if kind==0:
        return
    for choice in combinations(indices(top),2 if kind==3 else 1):
        selected = sum(1<<j for j in choice)
        yield selected if kind==1 else top^selected


def summarize(code,law,n,log):
    work = 0
    def accepts(s):
        nonlocal work
        for q,x in log:
            work += 1
            if predicted(law,s,q)!=x:
                return False
        return bool(s)
    a = proposal(code,n,log)
    if not accepts(a):
        return (),work
    for b in mutations(a,code[3]):
        if a!=b and accepts(b):
            return (a,b),work
    return (a,),work


def decide(reader,n,log,ablate=False):
    evidence = []
    count = 0
    for k,law in enumerate(reader[20][:2]):
        spec = list(reader[21][4*k:4*k+4])
        if ablate:
            spec[3] = 0
        possible,c = summarize(spec,law,n,log)
        # The first entry is a candidate. A second, different
        # possibility is enough to require a refusal. The table,
        # log and allowable mask still describe the entire family.
        evidence.append(possible)
        count += c
    events = [(0,1,0,s,0,0,0) for bucket in evidence for s in bucket]
    if events and all(permit(reader[19],events[:1],[e]) for e in events[1:]):
        return events[0][3],evidence,count
    return None,evidence,count


def search(law,n,problems):
    # Match a useful maximal candidate for every nonempty family,
    # then classify exact, impossible and ambiguous on every trace.
    tested = evaluations = 0
    survivors = []
    examples = {}
    for template in product(range(4),repeat=3):
        tested += 1
        for log,top,category in problems:
            if top and proposal((*template,0),n,log)!=top:
                examples.setdefault(str(template[0]),(template,log,top))
                break
        else:
            survivors.append(template)
    attempts,success = [],[]
    for base,kind in product(survivors,range(4)):
        program = list(base)+[kind]
        total = 0
        first = None
        failed = 0
        for log,top,num in problems:
            observed,c = summarize(program,law,n,log)
            total += c
            if len(observed)!=num or (num and observed[0]!=top):
                failed += 1
                if first is None:
                    first = (log,top,num,observed)
        evaluations += total
        attempts.append([program,total,failed,first])
        if not failed:
            success.append((total,program))
    check(success,'No exact family summary')
    return min(success)[1],dict(forms=tested,survivors=survivors,examples=examples,
                                costs=attempts,virtual=evaluations)
