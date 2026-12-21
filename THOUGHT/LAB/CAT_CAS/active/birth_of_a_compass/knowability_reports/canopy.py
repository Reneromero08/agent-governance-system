"""Learn a forest from verified repairs. No fixture imports.

FRAME: readout
OFF-FRAME: exact aggregate diagnosis and repair of anonymous binary channels
CARRIER: catalytic_tape
REPRO: python3 -B audit_canopy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, pricing and reusing self-generated count programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""

def fee(size):
    return size + 8*size.bit_length()


def leaves(tree):
    if isinstance(tree,int):
        return [tree]
    return leaves(tree[0])+leaves(tree[1])


def midpoint(xs):
    if len(xs)==1:
        return xs[0]
    k = len(xs)//2
    return [midpoint(xs[:k]),midpoint(xs[k:])]


def walk(sig,forest):
    blocks = [leaves(t) for t in forest]
    order = []
    while blocks:
        def key(x):
            return ((sig[order[-1]] ^ sig[x]).bit_count() if order else 0,x)
        _,i,rev = min((key(b[end]),i,end) for i,b in enumerate(blocks) for end in (0,-1))
        b = blocks.pop(i)
        order.extend(b[::-1] if rev else b)
    assert sorted(order)==list(range(len(sig)))
    return order


def compile_order(order,sig,h,mid=False):
    # First table excludes the root reading, already known from the caller.
    n = len(order)
    costs = [[0]*(n+1) for _ in range(n)]
    cuts = [[0]*(n+1) for _ in range(n)]
    tariffs = [fee(x) for x in range(n+1)]
    for i in reversed(range(n)):
        anybit = allbits = sig[order[i]]
        row = costs[i]
        for j in range(i+2,n+1):
            x = sig[order[j-1]]
            anybit |= x
            allbits &= x
            mixed = (anybit ^ allbits).bit_count()
            options = [(i+j)//2] if mid else range(i+1,j)
            best = None
            for k in options:
                price = row[k]+costs[k][j]+mixed*tariffs[min(k-i,j-k)]
                if best is None or price<best:
                    best = price
                    cuts[i][j] = k
            row[j] = best
    def tree(i,j):
        if i+1==j:
            return order[i]
        k = cuts[i][j]
        return [tree(i,k),tree(k,j)]

    # Second table decides how many independent root readings to buy.
    prefix,back = [0],[None]
    for j in range(1,n+1):
        val,i = min((prefix[i]+h*tariffs[j-i]+costs[i][j],i) for i in range(j))
        prefix.append(val)
        back.append(i)
    forest = []
    j = n
    while j:
        i = back[j]
        forest.append(tree(i,j))
        j = i
    return prefix[-1],forest[::-1]


def plan(state,mode,n=64):
    past,old = state
    units = list(range(n))
    if not past or mode=='single':
        return units,False,None,None
    h = len(past)
    sig = [sum(((v>>x)&1)<<i for i,v in enumerate(past)) for x in units]
    if mode=='exact':
        groups = {}
        for i,x in enumerate(sig):
            groups.setdefault(x,[]).append(i)
        return [midpoint(b) for b in groups.values()],False,None,None
    fresh = walk(sig,units)
    a,program = compile_order(fresh,sig,h,mode=='mid')
    b = None
    if mode in ('live','neg'):
        order = walk(sig,old)
        if order!=fresh:
            b,other = compile_order(order,sig,h)
            if b<a:
                return other,True,a,b
        else:
            b = a
    return program,False,a,b


def diagnose(forest,read):
    def expand(tree,keys,count):
        if count==0:
            return 0
        if count==len(keys):
            return sum(1<<x for x in keys)
        left,right = tree
        a,b = leaves(left),leaves(right)
        hit = read(a) if len(a)<=len(b) else count-read(b)
        return expand(left,a,hit) | expand(right,b,count-hit)

    mask = 0
    for root in forest:
        keys = leaves(root)
        mask |= expand(root,keys,read(keys))
    return mask


def update(state,forest,mask,mode):
    if mode=='single':
        return [[],[]]
    return [(state[0]+[mask])[-16:],forest if mode in ('live','neg') else []]
