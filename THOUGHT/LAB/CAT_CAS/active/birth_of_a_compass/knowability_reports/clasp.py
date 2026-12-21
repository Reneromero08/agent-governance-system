"""Learn a closed language and compile partial repairs without named gates.

FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B audit_clasp.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from itertools import product


def legal(f):
    return f[0] == 0 and f[-1] == 1 and all(
        f[x] <= f[x | (1<<i)] for x in range(16) for i in range(4))


def composition(table, args, space):
    # Evaluate an arbitrary truth table on bit-parallel columns.
    out = 0
    for x,value in enumerate(table):
        if not value:
            continue
        region = space
        for i,col in enumerate(args):
            region &= col if x>>i&1 else ~col
        out |= region
    return out


def close(f, cost):
    seeds = [sum(1<<x for x in range(8) if x>>j&1) for j in range(3)]
    recipes = {col:[i] for i,col in enumerate(seeds)}
    old = set()
    while True:
        layer = list(recipes)
        for args in product(layer,repeat=4):
            if all(x in old for x in args):
                continue
            cost['compositions'] += 1
            word = composition(f,args,255)
            recipes.setdefault(word,list(args))
        if len(layer) == len(recipes):
            return [[word,recipe] for word,recipe in recipes.items()]
        old = set(layer)


def discover(tables,cost):
    menu = {name:close(f,cost) for name,f in tables.items() if legal(f)}
    name = min(menu,key=lambda k:(-len(menu[k]),k))
    f = tables[name]
    guards = [[b,i] for b in range(2) for i in range(4)
              if all((x>>i&1)==b for x,y in enumerate(f) if y==b)]
    assert len({b for b,_ in guards}) == 1
    return dict(name=name,table=f,guards=guards,recipes=menu[name],
                sizes={k:len(v) for k,v in menu.items()})


def labels(rows,n):
    return [sum(1<<i for i,x in enumerate(rows) if x>>j&1) for j in range(n)]


def questions(cols, obligations, cost):
    # One path suffices if observing the forced polarity licenses all
    # remaining repairs. The caller constructs and verifies both outcomes.
    def blocked(a):
        return all(a & ~c for c in cols)

    def conflict(a):
        rest = a
        while rest:
            b = rest & -rest
            rest ^= b
            if blocked(a^b):
                a ^= b
        return a

    def lower(a):
        size = max((a&c).bit_count() for c in cols)
        assert size
        return (a.bit_count()-1)//size

    visited = set()
    best = None
    def visit(needs,path):
        nonlocal best
        if needs in visited and len(path) >= depth[needs]:
            return
        visited.add(needs)
        depth[needs] = len(path)
        cost['visits'] += 1
        assert cost['visits'] <= 1000000
        bad = [a for a in needs if blocked(a)]
        if not bad:
            if best is None or len(path)<len(best):
                best = path
            return
        floors = [lower(a) for a in bad]
        if best is not None and len(path)+max(floors) >= len(best):
            return
        witness = conflict(bad[floors.index(max(floors))])
        choices = [i for i,c in enumerate(cols) if c&witness]
        choices.sort(key=lambda i:(-sum((a&cols[i]).bit_count() for a in bad),i))
        for i in choices:
            visit(tuple(a&~cols[i] for a in needs),path+[i])
            if best is not None and len(path)+max(floors) >= len(best):
                break
    depth = {}
    visit(tuple(obligations),[])
    assert best is not None
    return best


def halve(mask):
    a = 0
    for _ in range(mask.bit_count()//2):
        a |= mask & -mask
        mask ^= mask & -mask
    return a,mask


def compile_branch(lib,cols,targets,domain,cost):
    n = len(cols)
    bank = cols[:]
    circuits = {}
    memo = {}
    def emit(inputs):
        if inputs not in circuits:
            circuits[inputs] = len(bank)
            bank.append(composition(lib['table'],[bank[i] for i in inputs],domain))
            assert len(circuits)<=100000
        return circuits[inputs]

    def merge(a,b,yes,no):
        # Choose a learned expression satisfying the actual residual
        # constraints. No truth table for combining the halves is supplied.
        for j in range(n):
            env = [a,b,j]
            zones = [domain]
            for wire in env:
                zones = ([z & ~bank[wire] for z in zones]+
                         [z & bank[wire] for z in zones])
            must = sum(1<<i for i,z in enumerate(zones) if z&yes)
            never = sum(1<<i for i,z in enumerate(zones) if z&no)
            if must&never:
                continue
            for word,recipe in lib['recipes']:
                cost['tried'] += 1
                if must & ~word or never & word:
                    continue
                used = {}
                def build(w):
                    if w not in used:
                        r = formulas[w]
                        used[w] = env[r[0]] if len(r)==1 else emit(tuple(map(build,r)))
                    return used[w]
                cost['fusions'] += 1
                return build(word)
        raise AssertionError('no learned composition realizes the local constraints')

    def realize(yes,no):
        if (yes,no) in memo:
            return memo[yes,no]
        for k,col in enumerate(bank):
            if not yes & ~col and not no & col:
                return k
        if yes.bit_count()>1:
            a,b = halve(yes)
            u,v = realize(a,no),realize(b,no)
        else:
            assert no.bit_count()>1
            a,b = halve(no)
            u,v = realize(yes,a),realize(yes,b)
        k = merge(u,v,yes,no)
        assert not yes & ~bank[k] and not no & bank[k]
        memo[yes,no] = k
        return k
    formulas = dict(lib['recipes'])
    outputs = [realize(y&domain,domain&~y) for y in targets]
    return dict(domain=domain,wires=list(map(list,circuits)),outputs=outputs)


def solve(lib,n,rows,targets,cost):
    cols = labels(rows,n)
    alive = (1<<len(rows))-1
    polarity = lib['guards'][0][0]
    def side(c):
        return c if polarity else alive^c
    good = list(map(side,cols))
    order = questions(good,list(map(side,targets)),cost)
    branches = []
    for j in order:
        success = alive & good[j]
        assert success
        branches.append(compile_branch(lib,cols,targets,success,cost))
        alive ^= success
    if alive:
        branches.append(compile_branch(lib,cols,targets,alive,cost))
    return dict(order=order,branches=branches)
