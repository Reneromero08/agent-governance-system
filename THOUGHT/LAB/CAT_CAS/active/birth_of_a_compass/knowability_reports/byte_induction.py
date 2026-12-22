"""Induce binary macros from unlabeled examples and fit new programs.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bytecode.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer of a learned language across anonymous image operators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
import numpy as np

BASE = 'ab-'
LIMIT = 600000


def sub(x,y):
    return np.maximum(x-y,0)


def run(code,x):
    """Postfix program with only raw loads, endpoints and clipped subtraction."""
    stack = []
    for op in code:
        if op=='-':
            y = stack.pop()
            stack[-1] = sub(stack[-1],y)
        elif op in '01':
            stack.append(np.full_like(x[0],255*int(op)))
        else:
            stack.append(x[ord(op)-97])
    assert len(stack)==1
    return stack[0]


def obstruction(x,y):
    use = ((x==0)|(x==255)).all(axis=1)
    return all(len(np.unique(y[use & (col==v)]))>1 for col in x.T for v in (0,255))


def leaves(x):
    return [(c,run(c,x.T)) for c in '01'+'abcdefghijklmnopqrstuvwxyz'[:x.shape[1]]]


def invent(x,outputs,short=False):
    blocked = sum(obstruction(x,y) for y in outputs)
    if not short and not blocked:
        return dict(macros=[],cost=0,blocked=0,distinct=0)
    wanted = {y.tobytes() for y in outputs}
    seen = {v.tobytes():p for p,v in leaves(x)}
    levels = [leaves(x)]
    cost = 0
    for size in range(1,3 if short else 6):
        layer = []
        for l in range(size):
            for a,u in levels[l]:
                for b,v in levels[size-l-1]:
                    cost += 1
                    z = sub(u,v)
                    key = z.tobytes()
                    if key not in seen:
                        seen[key] = a+b+'-'
                        layer.append((seen[key],z))
        levels.append(layer)
        if not short and wanted<=seen.keys():
            break
    selected = seen.keys() if short else wanted & seen.keys()
    return dict(macros=sorted(seen[k] for k in selected if seen[k]!=BASE and '-' in seen[k]),
                cost=cost,blocked=blocked,distinct=len(seen))


def fit(x,y,library,setup):
    """Identical branching search across live, cold and deletion arms."""
    nodes = leaves(x)
    derivation = {p:p for p,_ in nodes}
    width = len(nodes)
    bank = {}
    offered = set()
    ordinal = spent = candidates = rounds = 0
    budget = LIMIT-(setup+3)//4
    assert budget>0
    def done(code):
        return dict(code=code,expression=derivation.get(code),cost=spent,candidates=candidates,rounds=rounds,
                    blocked=obstruction(x,y))
    for c,v in nodes:
        if np.array_equal(v,y):
            return done(c)
    while True:
        rounds += 1
        pool = list(nodes)+[(p,z) for _,p,z in sorted(bank.values(),key=lambda t:t[0])[:64]]
        bank = {z.tobytes():bank[z.tobytes()] for p,z in pool[width:]}
        pairs = [(i,j) for i,(p,_) in enumerate(pool) for j,(q,_) in enumerate(pool)
                 if (p,q) not in offered]
        if not pairs:
            return done(None)
        offered.update((pool[i][0],pool[j][0]) for i,j in pairs)
        values = np.stack([z for _,z in pool])
        lengths = [p.count('-') for p,_ in pool]
        for number,macro in enumerate([BASE]+library):
            weight = macro.count('-')
            ca,cb = macro.count('a'),macro.count('b')
            eligible = [(i,j) for i,j in pairs if
                        weight+ca*lengths[i]+cb*lengths[j]<=256]
            for first in range(0,len(eligible),512):
                n = min(512,(budget-spent)//weight)
                if not n:
                    return done(None)
                chunk = eligible[first:first+n]
                i,j = np.asarray(chunk).T
                result = run(macro,(values[i],values[j]))
                err = np.abs(result-y).sum(axis=1)
                candidates += len(chunk)
                spent += weight*len(chunk)
                for (u,v),z,loss in zip(chunk,result,err,strict=True):
                    ordinal += 1
                    key = z.tobytes()
                    order = (int(loss),weight+ca*lengths[u]+cb*lengths[v],ordinal)
                    if key in bank and bank[key][0]<=order:
                        continue
                    code = ''.join(pool[u][0] if t=='a' else pool[v][0] if t=='b' else t
                                   for t in macro)
                    derivation.setdefault(code,[number,derivation[pool[u][0]],derivation[pool[v][0]]])
                    if not loss:
                        return done(code)
                    bank[key] = (order,code,z.copy())
                if n<512 and first+n<len(eligible):
                    return done(None)
                if len(bank)>4096:
                    bank = {t[2].tobytes():t for t in sorted(bank.values(),key=lambda t:t[0])[:64]}


def interpolate(x,corner):
    """Layer-cake extension of the observed Boolean table."""
    order = (-x).argsort(axis=1)
    high = np.take_along_axis(x,order,axis=1).astype(np.int32)
    idx = (1<<(x.shape[1]-1-order)).cumsum(axis=1)
    gaps = -np.diff(high,axis=1,append=0)
    return (gaps*corner[idx]).sum(axis=1)+(255-high[:,0])*int(corner[0])
