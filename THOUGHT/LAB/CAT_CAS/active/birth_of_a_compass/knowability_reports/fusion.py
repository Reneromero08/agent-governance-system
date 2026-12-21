"""Synthesize a reusable operation from a growing set of control policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_fusion.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning when a branching control can become a reusable operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256

from tally import members


class Cap(Exception):
    pass


def maximal(items):
    # Discard a set only in the presence of a verified superset.
    buckets = {}
    for s in items:
        buckets.setdefault(s.bit_count(),[]).append(s)
    saved,posting = {},{}
    for k in sorted(buckets,reverse=True):
        batch = []
        larger = (1 << len(saved))-1
        for s in buckets[k]:
            candidates = larger
            for j in members(s):
                candidates &= posting.get(j,0)
                if not candidates:
                    break
            if not candidates:
                batch.append(s)
        for s in batch:
            mark = 1 << len(saved)
            saved[s] = items[s]
            for j in members(s):
                posting[j] = posting.get(j,0) | mark
    return saved


def selector(q,w,zero,one):
    return (q,w,zero,one)


def project(pool,region):
    out = {}
    for s,t in pool.items():
        out.setdefault(s & region,t)
    return maximal(out)


def lift(game,pool,stats):
    # The new asks can use any previously synthesized controls as children.
    out = dict(pool)
    for q,w in game.probes.items():
        left = project(pool,game.full ^ q)
        right = project(pool,q)
        for a,t in left.items():
            for b,u in right.items():
                stats['products'] += 1
                if stats['products']>2_000_000:
                    raise Cap('products')
                key = a|b
                if key not in out:
                    out[key] = selector(q,w,t,u)
                if key==game.full:
                    return {key:out[key]}
                if len(out)>100_000:
                    raise Cap('masks')
    stats['raw_masks'] += len(out)
    return maximal(out)


def evaluate(f,q,x,U):
    return ((q if f >> (2+x) & 1 else 0) |
            ((U ^ q) if f >> x & 1 else 0))


def candidates(q,U,store,stats):
    # A truth table has one output for each (reply, retained bit).
    # Tightness follows from testing both constant assignments per bit.
    for fixed in (0,1):
        used = q if fixed else U^q
        recent = [f for j,f in store if j==fixed]
        for f in recent+[j for j in range(16) if j not in recent]:
            stats['truth_checks'] += 1
            images = tuple(evaluate(f,q,x,U) for x in (0,1))
            # First simulate arbitrary original choices from above.
            if any(((used if not x else U) & ~v) for x,v in enumerate(images)):
                continue
            # Can some concrete substitute even in principle realize this?
            if any(v & ~(used if not x else U) for x,v in enumerate(images)):
                continue
            yield fixed,f,images
            break


def compile_ops(game,pool,store,stats,sham):
    ops = {}
    failures = []
    for q,w in game.probes.items():
        available = []
        for side,f,(zero,one) in candidates(q,game.full,store,stats):
            for s,t in pool.items():
                stats['fits'] += 1
                if not zero & ~s or sham:
                    # Check the fixed policy sandwich, not only its type.
                    fixed = q if side else game.full^q
                    if not sham:
                        assert zero==fixed & s and one==((fixed & s)|(game.full^fixed))
                    available.append((zero.bit_count(),side,f,zero,one,s,t))
                    break
        if not available:
            failures.append(q)
            continue
        _,side,f,zero,one,s,t = max(available,key=lambda a:a[0])
        if (side,f) not in store and not sham:
            store.append((side,f))
        if one!=game.full:
            raise Cap('unsupported map')
        # The bit map is extensive. Its table now identifies every bit
        # it can discharge, irrespective of the unknown incoming program.
        if zero:
            ops.setdefault(zero,(q,w,side,f,s,t))
    return ops,failures


def residual(game,pool,ops,stats):
    use = list(maximal(ops))
    incident = [[] for _ in range(game.n)]
    for a in use:
        for x in members(a):
            incident[x].append(a)

    @lru_cache(None)
    def search(s):
        stats['residual'] += 1
        if stats['residual']>200_000:
            raise Cap('residual')
        if not s:
            return ()
        # Independent obligations cannot benefit from the same operation.
        # Factor their costs before branching. Prefer a boundary bit.
        component = wave = s & -s
        while wave:
            touched = 0
            for i in members(wave):
                for a in incident[i]:
                    touched |= a
                    stats['incidences'] += 1
            wave = touched & s & ~component
            component |= wave
        if component != s:
            left = search(component)
            right = search(s ^ component)
            return None if left is None or right is None else left+right
        x = min(members(s),key=lambda i:(len(incident[i]),sum((s&a).bit_count()
                                                               for a in incident[i])))
        if not incident[x]:
            return None
        lower = (s.bit_count()+width-1)//width
        best = None
        for a in sorted(incident[x],key=lambda a:-(a&s).bit_count()):
            stats['branches'] += 1
            if stats['branches']>2_000_000:
                raise Cap('branches')
            rest = s & ~a
            if best and rest.bit_count() > (len(best)-2)*width:
                continue
            path = search(rest)
            if path is not None and (best is None or len(path)+1<len(best)):
                best = (a,)+path
                if len(best)==lower:
                    break
        return best

    width = max(map(int.bit_count,use),default=1)
    best,origin = None,None
    for state in pool:
        need = game.full^state
        if best and need.bit_count()>(len(best)-1)*width:
            continue
        path = search(need)
        if path is not None and (best is None or len(path)<len(best)):
            best,origin = path,state
    if best is None:
        return None,None,None
    node = pool[origin]
    for a in reversed(best):
        q,w,side,f,s,t = ops[a]
        node = selector(q,w,node,t) if side else selector(q,w,t,node)
    return node,origin,best


def materialize(node,belief):
    # Remove questions with a determined answer on the visited belief.
    if len(node)==1:
        return dict(act=node[0])
    q,w,t,u = node
    if not belief & q:
        return materialize(t,belief)
    if not belief & ~q:
        return materialize(u,belief)
    return dict(ask=w,children=[materialize(t,belief & ~q),materialize(u,belief&q)])


def run(game,store,mode='live'):
    stats = Counter()
    seed = maximal({s:(w,) for s,w in game.finish.items()})
    pool = seed
    history = []
    result = dict(work=stats,layers=history)
    try:
        while True:
            d = len(history)
            log = dict(size=len(pool),best=max(map(int.bit_count,pool)),
                       digest=sha256(str(sorted(pool)).encode()).hexdigest())
            history.append(log)
            if game.full in pool:
                result.update(status='complete',depth=d,tree=materialize(pool[game.full],game.full))
                break
            if mode!='binary':
                ops,fail = compile_ops(game,seed if mode=='erase' else pool,store,stats,mode=='sham')
                log.update(missing=fail,derived=len(ops))
                if not fail:
                    node,origin,path = residual(game,pool,ops,stats)
                    log['ops'] = [(a,q,side,f,s) for a,(q,w,side,f,s,t) in ops.items()]
                    if path is None:
                        result.update(status='wall')
                    else:
                        result.update(status='compiled',depth=d+len(path),origin=origin,path=path)
                        if mode!='sham':
                            result['tree'] = materialize(node,game.full)
                    break
                if mode=='erase':
                    result.update(status='no_rewrite')
                    break
            next_pool = lift(game,pool,stats)
            if next_pool.keys()==pool.keys():
                result.update(status='wall')
                break
            pool = next_pool
    except Cap as e:
        result.update(status='cap',limit=str(e))
    result['memory'] = tuple(store)
    return result
