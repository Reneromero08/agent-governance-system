"""Hidden evaluators for disjoint domains. Only the paid interface is public.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from random import Random
from evidence import check
from meter import World,synthetic
from transfer_banks import signed


def cases():
    for family,offset in [('linear',5108130),('ring',7193370)]:
        for n in (16,24,40):
            for j in range(6):
                yield family,n,offset+100*n+j
    for j in range(8):
        yield 'ordered',24,7401300+j
    for j in range(4):
        yield 'hidden',16,8269000+j
    yield 'B3',48,9571303
    yield 'B4',384,9571304


def build(family,n,seed):
    rng = Random(seed)
    if family=='linear':
        task = rng.randrange(1,64)
        want = [(x&task).bit_count()%2 for x in range(64)]
        def instrument():
            directions = rng.sample(range(1,64),3)
            return [sum(((x&d).bit_count()%2)<<k for k,d in enumerate(directions)) for x in range(64)]
        return World([instrument() for _ in range(n)],want)
    if family=='ring':
        size = 2*n+1
        want = rng.choices([0,1],k=size)
        columns = []
        for center in rng.sample(range(size),n):
            divisor = rng.choice((1,2,3))
            columns.append([min((j-center)%size,(center-j)%size)//divisor for j in range(size)])
        return World(columns,want)
    if family=='ordered':
        return synthetic(n,seed,directed=True)
    if family=='hidden':
        columns = [[(i&mask).bit_count()%2 for i in range(32)]
                   for mask in rng.choices(range(1,16),k=n)]
        return World(columns,[i>>4 for i in range(32)])
    check(family in ('B3','B4'),'Unknown task')
    lib = signed()
    group = lib.group(int(family[1]))
    inv = [lib.inverse(f) for f in group]
    actions = list(group)
    rng.shuffle(actions)
    check(len(actions)==n,'Missing probes')
    return World([lib.replies(a,group,inv) for a in actions],[int(f[0]*f[1]>0) for f in group])
