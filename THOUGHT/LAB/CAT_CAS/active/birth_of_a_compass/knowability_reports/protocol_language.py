"""Synthesize a binary opcode using only equality feedback from anonymous endpoints.

FRAME: readout
OFF-FRAME: identifying anonymous dispatcher configurations by opaque response equality
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_language.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing transferable instruments across noncommuting protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic software services, no hardware claim
"""
from folio import Regions


def inv(w):
    return w[::-1].swapcase()


def opcode(key,a,b):
    if key=='join':
        return a+b
    if key=='difference':
        return a+inv(b)
    if key=='transport':
        return a+b+inv(a)
    if key=='commutator':
        return a+b+inv(a)+inv(b)
    raise ValueError(key)


def execute(tree,x,y):
    if tree=='X':
        return x
    if tree=='Y':
        return y
    if tree[0]=='inverse':
        return inv(execute(tree[1],x,y))
    return opcode(tree[0],execute(tree[1],x,y),execute(tree[2],x,y))


def grammar():
    bank = {1:{'X':(0,'X'),'Y':(0,'Y')}}
    for n in range(1,7):
        batch = bank.setdefault(n,{})

        def offer(w,c,node):
            if any(x==y.swapcase() for x,y in zip(w,w[1:])):
                return
            if w not in batch or c<batch[w][0]:
                batch[w] = c,node

        for op,p,q in [('join',1,1),('difference',1,1),
                       ('transport',2,1),('commutator',2,2)]:
            for j in range(1,n):
                k,r = divmod(n-p*j,q)
                if r or k<1:
                    continue
                for a,(ca,ta) in bank[j].items():
                    for b,(cb,tb) in bank[k].items():
                        offer(opcode(op,a,b),1+ca+cb,[op,ta,tb])
        for w,(cost,node) in list(batch.items()):
            offer(inv(w),cost+1,['inverse',node])
        for w in sorted(batch):
            cost,node = batch[w]
            yield w,cost,node


def legacy(period):
    return ['X'*i+'Y'*j for i in range(period) for j in range(period)]


def region(b,bits,index=0):
    if not any(bits):
        return 0
    if all(bits):
        return 1
    return b.branch(index,region(b,bits[::2],index+1),
                    region(b,bits[1::2],index+1))


def synthesize(period,query):
    # One reference pair per atom of Folio's unresolved region.
    b = Regions(5)
    open_region = 1
    for w in legacy(period):
        tied = [a==z for a,z in query(w)]
        open_region = b.apply(open_region,region(b,tied))
    missing = b.mass(open_region)
    if not missing:
        return None,missing,[]
    records = []
    best,installed = None,None
    for w,cost,node in grammar():
        separated = [a!=z for a,z in query(w)]
        gain = b.mass(b.apply(open_region,region(b,separated)))
        records.append([w,cost,gain])
        key = (-gain,len(w),cost,w)
        if gain and len(set(w.upper()))==2 and (best is None or key<best):
            best,installed = key,node
    return installed,missing,records


def match(period,bindings,read,slot=None,direct=None):
    # The same dispatch loop runs after deletion with its only slot empty.
    possible = [set(range(16)) for _ in range(16)]
    for channel,targets in enumerate(bindings):
        separated = False

        def refine(word):
            ref,test = read(channel,word)
            groups = {}
            for i,v in enumerate(ref):
                groups.setdefault(v,set()).add(i)
            for j,v in enumerate(test):
                possible[j].intersection_update(groups[v])
            return len(groups)>1

        for w in legacy(period):
            separated |= refine(w)
        if separated:
            continue
        for k,(i,j) in enumerate(targets):
            x,y = 'X'*i,'Y'*j
            if slot is not None:
                w = execute(slot,x,y)
            elif direct is not None:
                w = ''.join({'X':x,'Y':y,'x':inv(x),'y':inv(y)}[a]
                            for a in direct[channel][k])
            else:
                break
            if refine(w):
                break
    return [next(iter(s)) if len(s)==1 else None for s in possible]
