"""Beam search with a replaceable arithmetic ranking program.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_search_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a beam priority from failed self-reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
import numpy as np
from byte_induction import BASE,leaves,run,obstruction

FEATURES = "eflumvwpcts"
OPS = {"+":np.add, "-":np.subtract, "*":np.multiply, "<":np.minimum,
       ">":np.maximum, "~":np.negative, "|":np.abs}


def priority(rule,z,y,err,size,rng):
    if rule=="e":
        return err
    if rule=="random":
        return rng.random(len(z))
    if rule=="small":
        return size
    x = z.astype(np.int64)
    b = y.astype(np.int64)
    u,v = x.mean(axis=1)/255,b.mean()/255
    m,w = (x*x).mean(axis=1)/65025,(b*b).mean()/65025
    p = (x*b).mean(axis=1)/65025
    std = np.sqrt(np.maximum(0,m-u*u))
    cov = p-u*v
    if rule=="corr":
        denom = std*np.sqrt(max(0,w-v*v))
        return np.divide(-abs(cov),denom,out=np.zeros_like(cov),where=denom>0).round(12)
    feats = dict(zip(FEATURES,(err/len(y)/255,(x==b).mean(axis=1),(x<b).mean(axis=1),
                              u,m,v,w,p,cov,std,size/256),strict=True))
    stack = []
    for ch in reversed(rule):
        if ch in OPS:
            stack.append(OPS[ch](*(stack.pop() for _ in range(OPS[ch].nin))))
        else:
            stack.append(feats[ch])
    assert len(stack)==1
    return np.broadcast_to(np.round(stack[0],12),err.shape)


def intermediates(expr,x,library):
    """Observe behavior of proper internal nodes only, never expanding inside a macro."""
    found = {}
    def visit(t):
        if isinstance(t,str):
            return t,run(t,x.T)
        op,left,right = t
        p,a = visit(left)
        q,b = visit(right)
        macro = ([BASE]+library)[op]
        code = ''.join(p if c=='a' else q if c=='b' else c for c in macro)
        z = run(macro,(a,b))
        if t is not expr:
            found[z.tobytes()] = code
        return code,z
    if expr:
        visit(expr)
    return found


# Pinned 035 expansion with a configurable budget, width, priority and passive telemetry.
def solve(x,y,library,rule,width_limit,budget,seed=0,watch=None):
    """Identical branching search across live, cold and deletion arms."""
    nodes = leaves(x)
    derivation = {p:p for p,_ in nodes}
    width = len(nodes)
    bank = {}
    offered = set()
    ordinal = spent = candidates = rounds = 0
    rng = np.random.default_rng(seed)
    watch = watch or {}
    generated, dropped = set(), {}
    closest = min(int(np.abs(y-z).sum()) for _,z in nodes)
    assert budget>0
    def done(code):
        return dict(code=code,expression=derivation.get(code),cost=spent,candidates=candidates,rounds=rounds,
                    blocked=obstruction(x,y),best=closest,drops=dropped)
    for c,v in nodes:
        if np.array_equal(v,y):
            return done(c)
    while True:
        rounds += 1
        pool = list(nodes)+[(p,z) for _,p,z in sorted(bank.values(),key=lambda t:t[0])[:width_limit]]
        bank = {z.tobytes():bank[z.tobytes()] for p,z in pool[width:]}
        for key in sorted(generated-bank.keys()):
            dropped.setdefault(watch[key],rounds-1)
        generated.clear()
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
                closest = min(closest,int(err.min()))
                size = np.asarray([weight+ca*lengths[u]+cb*lengths[v] for u,v in chunk])
                scores = priority(rule,result,y,err,size,rng)
                candidates += len(chunk)
                spent += weight*len(chunk)
                for (u,v),z,loss,score in zip(chunk,result,err,scores,strict=True):
                    ordinal += 1
                    key = z.tobytes()
                    if key in watch:
                        generated.add(key)
                    order = (float(score),weight+ca*lengths[u]+cb*lengths[v],ordinal)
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
                    bank = {t[2].tobytes():t for t in sorted(bank.values(),key=lambda t:t[0])[:width_limit]}
