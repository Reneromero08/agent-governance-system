"""The only external observation is the complex scalar returned by a word.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_echo.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated tests and representation growth from complex returns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear software experiments with exact complex observations
"""
from itertools import permutations,product
from sympy import QQ_I

ZERO,ONE = QQ_I.zero,QQ_I.one


def flip(x):
    return QQ_I(x.x,-x.y)


def partner(word,sigma):
    return ''.join(sigma[int(a)] for a in reversed(word))


def hypotheses(letters):
    return [''.join(p) for p in permutations(letters)
            if all(p[int(p[i])]==a for i,a in enumerate(letters))]


def dot(row,col):
    assert len(row)==len(col)
    return sum((x*y for x,y in zip(row,col) if x and y),ZERO)


def apply(matrix,x):
    return [dot(row,x) for row in matrix]


def coordinates(model,observation):
    return apply(model['inverse'],[observation(q) for q in model['tests']])


class Stop(Exception):
    pass


def learn(sensor,device,memory,mode='live',oracle=None,deny=lambda _:False):
    letters = '0123'
    possible = list(memory.get(device,hypotheses(letters))) if oracle is None else [oracle]
    start = possible.copy()
    cache = {}
    prep,tests = [''],['']
    inv = [[ONE]]
    edges,log,rejections = {},[],[]
    stats = dict(ops=0,terms=0,proposed=0,comparisons=0,deletions=0)
    status = 'open'

    def ask(word):
        if word not in cache:
            cost = len(word)*2
            if len(word)>128 or len(cache)>=25000 or stats['ops']+cost>2000000:
                raise Stop('cap')
            stats['ops'] += cost
            h = cache[word] = sensor(word)
            if mode not in ('broad','fixed'):
                for sigma in possible.copy():
                    other = partner(word,sigma)
                    if other in cache:
                        stats['comparisons'] += 1
                        if h!=flip(cache[other]):
                            possible.remove(sigma)
                            rejections.append((sigma,word,other))
                if not possible:
                    raise Stop('contradiction')
        return cache[word]

    def cross(row,col):
        stats['terms'] += sum(1 for x,y in zip(row,col) if x and y)
        return dot(row,col)

    def challenge(p,c):
        if mode=='broad':
            for q in tests:
                for a in letters:
                    yield a+q
        else:
            for term in [p]+[s for s,x in zip(prep,c) if x]:
                for sigma in possible.copy():
                    if sigma in possible:
                        yield partner(term,sigma)

    try:
        if ask('')!=ONE:
            raise Stop('source')
        if mode=='fixed':
            for n in (1,2):
                for w in product(letters,repeat=n):
                    ask(''.join(w))
            raise Stop('observations')
        for j,base in enumerate(prep):
            for a in letters:
                p = base+a
                b = [ask(p+q) for q in tests]
                c = [cross(row,b) for row in inv]
                tried = set(tests)
                refused = False
                for q in challenge(p,c):
                    stats['proposed'] += 1
                    if q in tried:
                        continue
                    tried.add(q)
                    if deny(q):
                        refused = True
                        stats['deletions'] += 1
                        continue
                    u = [ask(s+q) for s in prep]
                    forecast = cross(u,c)
                    actual = ask(p+q)
                    delta = actual-forecast
                    if not delta:
                        continue
                    if mode=='two' and len(prep)>=2:
                        raise Stop('capacity')
                    # Border the current response matrix by a witnessed pivot.
                    v = [cross(u,col)/delta for col in zip(*inv)]
                    inv = [[t+x*y for t,y in zip(row,v)]+[-x/delta]
                           for row,x in zip(inv,c)]+[[-y for y in v]+[ONE/delta]]
                    stats['terms'] += sum(bool(x) for x in c)*sum(bool(y) for y in v)
                    log.append(dict(parent=j,p=p,q=q,c=c,actual=actual,predicted=forecast,
                                    reads=len(cache),ops=stats['ops'],hypotheses=len(possible)))
                    edges[j,a] = [ZERO]*len(prep)+[ONE]
                    prep.append(p)
                    tests.append(q)
                    break
                else:
                    if not refused:
                        edges[j,a] = c
        if len(edges)==len(letters)*len(prep):
            status = 'certified'
    except Stop as exc:
        status = str(exc)
    if status=='certified':
        memory[device] = possible.copy()
    for col in edges.values():
        col.extend([ZERO]*(len(prep)-len(col)))
    return dict(status=status,prep=prep,tests=tests,inverse=inv,edges=edges,
                log=log,cache=cache,stats=stats,start=start,after=possible,
                eliminated=rejections)
