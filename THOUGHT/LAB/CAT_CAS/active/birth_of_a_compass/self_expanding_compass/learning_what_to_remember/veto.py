"""Adapt the inherited equality test by transforming observations of two histories.

FRAME: bridge
CONSTRUCTION INPUTS: prior instructions, anonymized histories and paid binary feedback
VERIFICATION INPUTS: hidden partitions, unavailable labels and fresh menus after policy freeze
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from collections import Counter
from itertools import permutations,product
from random import Random

from evidence import check,ident,accepts

# Sites are actions. Each site reports one paid result for each history.
# The program filters sites then maps their readings to the two arguments
# of the previous decision test. No action identifier enters this map.
FIELDS = ('constant','first','second','parity','sum')


def transform(veto,program,mask):
    keep,need,signal = program
    positions = []
    for j in range(4):
        if mask&keep&(1<<j):
            x,y = divmod(j,2)
            positions.append((0,x,y,x^y,x+y))
    return accepts(veto,[v[need] for v in positions],[(v[signal],) for v in positions])


def compile_test(veto,program):
    return sum(int(transform(veto,program,mask))<<mask for mask in range(16))


def signature(a,b,full):
    return int(bool(full&~(a|b)))+2*int(bool(b&~a))+4*int(bool(a&~b))+8*int(bool(a&b))


def library():
    return [[k,n,s] for k in range(1,16) for n,s in permutations(range(len(FIELDS)),2)]


def replay(rows,n):
    # No menu labels. Try candidate policies and observe whether a possible
    # success is lost on any two options, for either history.
    attempts = 0
    for order in permutations(range(n)):
        attempts += 1
        for row in rows:
            failed = False
            for a in order:
                if row>>a&1:
                    if failed:
                        break
                else:
                    failed = True
            else:
                continue
            break
        else:
            return order,attempts
    return None,attempts


def prior(veto,a,b,n):
    # Ask the tenth reader to preserve the outcome of every possible probe.
    labels = [r>>k&1 for r in (a,b) for k in range(n)]
    return accepts(veto,labels,[(k,) for _ in (a,b) for k in range(n)])


def induce(veto):
    candidates = [(p,compile_test(veto,p)) for p in library()]
    log,observations = [],[]
    costs = Counter()
    current = None
    for n in (2,3,4):
        cases = list(product(range(1<<n),repeat=2))
        Random(47003+n).shuffle(cases)
        for a,b in cases:
            m = signature(a,b,(1<<n)-1)
            intact = prior(veto,a,b,n)
            ranking,attempts = replay((a,b),n)
            ok = ranking is not None
            costs['trials'] += 2*n
            costs['permutations'] += attempts
            costs['pairs'] += 1
            costs['shareable'] += int(ok)
            costs['old_accept'] += int(intact)
            check(ok or not intact,'Unsafe parent')
            observations.append((m,ok))
            pred = intact if current is None else (current[1]>>m)&1
            if pred==ok:
                continue
            candidates = [(p,r) for p,r in candidates if all((r>>j)&1==z for j,z in observations)]
            check(candidates,'No rewrite observed')
            current = min(candidates,key=lambda t:(t[0][0].bit_count(),t[0]))
            log.append(dict(step=len(observations),width=n,payments=[a,b],pattern=m,
                            ranking=ranking,expected=ok,proposal=current[0],survivors=len(candidates)))
    remaining = [p for p,r in candidates if all((r>>j)&1==z for j,z in observations)]
    check(log and current[0] in remaining,'No repeatable failure')
    return current[0],dict(metrics=dict(costs),history=log,remaining=remaining,
                           tested=len(library()),digest=ident(observations))


def validate(veto,rule):
    decisions = compile_test(veto,rule)
    stats = Counter()
    for n in (5,6,7):
        rng = Random(328700+n)
        for _ in range(48):
            a,b = rng.choices(range(1<<n),k=2)
            ranking,attempts = replay((a,b),n)
            ok = ranking is not None
            check((decisions>>signature(a,b,(1<<n)-1))&1==ok,'Failed pair test')
            stats['pairs'] += 1
            stats['permutations'] += attempts
            stats['shared'] += int(ok)
            stats['legacy'] += int(prior(veto,a,b,n))
    check(stats['shared']>stats['legacy'],'No improvement')
    return dict(stats)
