"""Select a finite query program by competing for exact certificates under truncation.

FRAME: bridge
CONSTRUCTION INPUTS: inherited challenge and observation model, shape of a query and a bit limit
VERIFICATION INPUTS: literal support enumeration and separately generated passive banks
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from itertools import product
from functools import cache
from evidence import check,ident
from bundle_search import class_of
from reconsider_stop import search


def instruction(b,step,word):
    # Three atoms for a name's rank relative to a moving pivot.
    pivot = (b//2+step)%b
    return tuple(i for i in range(b) if word>>(int(i>=pivot)+int(i>pivot))&1)


@cache
def examples(b):
    return tuple(tuple(i for i in range(b) if mask>>i&1) for mask in range(1,1<<b))


@cache
def classify(b,step,word,law):
    xs = set(instruction(b,step,word))
    return tuple(law[class_of(xs,s)] for s in examples(b))


def fit(law):
    # Independent of the outer search. A context is a positive group in
    # which at least one live name is known to remain. The literal
    # semantic oracle checks when the record admits only one subset.
    costs = []
    for program in product(range(8),repeat=3):
        wins = paid = fields = 0
        for b in range(2,8):
            q0 = instruction(b,0,program[0])
            if not 0<len(q0)<b:
                continue
            left = classify(b,0,program[0],law)
            for v in (0,1):
                survivors = [j for j,z in enumerate(left) if z==v]
                if not survivors:
                    continue
                for t in range(1,min(2,b-1)+1):
                    paid += len(survivors)
                    fields += len(q0)*len(survivors)
                    if len(survivors)==1:
                        wins += 1
                    elif t>1:
                        q1 = instruction(b,1,program[1+v])
                        if not 0<len(q1)<b or q1==q0:
                            continue
                        right = classify(b,1,program[1+v],law)
                        paid += len(survivors)
                        fields += len(q1)*len(survivors)
                        count = sum(right[j] for j in survivors)
                        wins += int(count==1)+int(len(survivors)-count==1)
        costs.append(([-wins,paid,fields],list(program)))
    score,edit = min(costs)
    return edit,dict(metrics=score,tested=len(costs),tied=sum(x[0]==score for x in costs),
                     scores=ident(costs),first=[p for x,p in costs if x==score])


def final_group(items,t,edit,ask):
    # Same positive-clause certificate test for every shape, including
    # direct probing. Empty and repeated queries supply no information.
    possible = set(items)
    positives = [possible.copy()]
    tested = {tuple(items)}
    v = None
    for step in range(t):
        word = edit[0] if not step else edit[1+v]
        subset = tuple(items[i] for i in instruction(len(items),step,word))
        if not subset or subset in tested:
            break
        tested.add(subset)
        v = ask(set(subset))
        if v:
            positives.append(set(subset))
        else:
            possible.difference_update(subset)
        constraints = [s&possible for s in positives]
        if not all(constraints):
            return None
        forced = set().union(*(s for s in constraints if len(s)==1))
        if forced==possible:
            return sorted(forced)
    return None


def controller(n,cap,model,stop,edit,ask,method):
    # Run the actual stored stop test. A suspended search issues its
    # positive-group witness before we offer an alternative continuation.
    log = {}
    def signal(xs,op):
        key = tuple(sorted(xs))
        if key not in log:
            check(len(log)<cap and op==model[:2],'Budget or operation')
            log[key] = ask(xs,op)
        return log[key]
    if method=='parent':
        return search(n,cap,model,stop,signal)['answer']
    prefix = search(n,cap,model,stop[:2]+[0],signal)
    if prefix['answer'] is not None:
        return prefix['answer']
    if len(log)==cap:
        return search(n,cap,model,stop,signal)['answer']
    event, = prefix['passes']
    unresolved = event['probe']
    check(event.get('reading')==1,'Wrong resumption')
    limit = cap-len(log)
    if len(unresolved)<=limit or len(unresolved)==1:
        # Reuse the inherited scanner and the already purchased bits.
        return search(n,cap,model,stop,signal)['answer']
    active = [2,2,2] if method=='single' else edit
    answer = final_group(unresolved,limit,active,lambda xs:signal(xs,model[:2]))
    return None if answer is None else sorted(event['choice']+answer)
