"""Synthesize balanced readings, then learn from deletions of paid steps.

FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""

INITIAL = [1.,0.,0.,0.,0.]


def code(v):
    # At most 18 loads, each component <= 31 in 2D. No cross-axis carries.
    return v[0]+(2048*v[1] if len(v)>1 else 0)


def extend(book,handle,value):
    later = book.copy()
    for old,program in book.items():
        for sign in (1,-1):
            x = old+sign*value
            if x not in later or len(later[x])>len(program)+1:
                later[x] = program+(sign*(handle+1),)
    return later


def features(v,target,price,scale):
    gap = min(sum(abs(a-s*b) for a,b in zip(v,target)) for s in (1,-1))
    area = abs(v[0]*target[-1]-v[-1]*target[0])
    return [max(map(abs,v))/scale,sum(map(abs,v))/scale,-gap/scale,
            -price/18,-area/(scale*scale)]


def score(w,x):
    return sum(a*b for a,b in zip(w,x))


def solve(offsets,target,w,read):
    book = {0:()}
    known,log,menus = {},[],[]
    scale = max(1,max(max(map(abs,v)) for v in offsets))
    peak = 1
    while target not in known:
        options = {i:book[-code(v)] for i,v in enumerate(offsets)
                   if i not in known and -code(v) in book}
        if not options:
            break
        menu = {i:features(offsets[i],offsets[target],len(p)+1,scale)
                for i,p in options.items()}
        menus.append(menu)
        pick = target if target in menu else max(menu,key=lambda i:score(w,menu[i]))
        recipe = options[pick]+(pick+1,)
        residual = read(recipe)
        value = tuple(a+b for a,b in zip(offsets[pick],residual))
        known[pick] = code(value)
        log.append([list(recipe),list(residual)])
        if pick!=target:
            book = extend(book,pick,known[pick])
            peak = max(peak,len(book))
    return log,known,menus,peak


def teach(offsets,target,weights,known,menus):
    w = weights[:]
    if target not in known:
        return w,[],[],0

    # Replay only on this device's paid evidence. No calls to the meter.
    work = 0
    def possible(order):
        nonlocal work
        sums = {0}
        for i in order:
            if -code(offsets[i]) not in sums:
                return False
            if i!=target:
                x = known[i]
                work += 2*len(sums)
                sums = sums | {a+x for a in sums} | {a-x for a in sums}
        return True

    keep = list(known)
    for k in reversed(range(len(keep)-1)):
        shorter = keep[:k]+keep[k+1:]
        if possible(shorter):
            keep = shorter
    examples = []
    order = list(known)
    for pos,i in enumerate(order):
        if i in keep:
            continue
        j = next(x for x in order[pos+1:] if x in keep)
        menu = menus[pos]
        if j!=target and j in menu and score(w,menu[j])<=score(w,menu[i]):
            w = [a+(b-c) for a,b,c in zip(w,menu[j],menu[i])]
            examples.append([j,i])
    return w,keep,examples,work
