"""Infer a streaming controller and learn exclusions from failed predictions.

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B audit_peel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from itertools import combinations,product


class Cap(Exception):
    pass


def predict(model,point):
    base,sequence = model
    z = base
    for i,table in sequence:
        if i in point:
            z = table[z][point[i]]
    return z


def build(n,q,d,query,bank,mode):
    """Sparse points are sorted tuples of (sensor,nonzero symbol)."""
    work = dict(queries=0,plans=0,comparisons=0,conditions=0,table_cells=0)
    seen,conflicts,history = {},[[] for _ in range(n)],[]
    def ask(x):
        if x not in seen:
            if len(seen)>=100000:
                raise Cap
            seen[x] = query(x)
            work['queries'] += 1
        return seen[x]

    def infer(i,j):
        # At j alone every possible pre-state is realized.
        rows = [None]*q
        for b in range(q):
            ref = ((j,b),) if b else ()
            z = ask(ref)
            assert rows[z] is None
            rows[z] = [z]+[ask(tuple(sorted(ref+((i,a),)))) for a in range(1,q)]
        work['table_cells'] += q*q
        return rows

    def propose():
        pending = list(range(n))
        reverse = []
        while len(pending)>1:
            mask = sum(1<<s for s in pending)
            choices = pending[-1:] if mode=='fixed' else pending
            for i in choices:
                for need in conflicts[i]:
                    work['conditions'] += 1
                    if not need & ~mask:
                        break
                else:
                    break
            else:
                return None,pending
            pending.remove(i)
            j = pending[0]
            reverse.append((i,j,infer(i,j)))
        i, = pending
        rows = [[ask(())]+[ask(((i,a),)) for a in range(1,q)]]*q
        return [(i,None,rows)]+reverse[::-1],[]

    def points():
        for k in range(1,min(d,n)+1):
            recent = [tuple(p) for p in bank.get(str(k),[])]
            other = [p for p in product(range(1,q),repeat=k) if p not in recent]
            for values in recent+other:
                for pos in combinations(range(n),k):
                    yield tuple(zip(pos,values))

    def learn():
        base = ask(())
        while True:
            if work['plans']>=4096:
                raise Cap
            work['plans'] += 1
            plan,core = propose()
            if plan is None:
                return dict(status='impossible',core=core)
            model = base,[(i,t) for i,_,t in plan]
            # Record the order once per failed experiment, not all sample traces.
            for x in points():
                if work['comparisons']>=30000000:
                    raise Cap
                work['comparisons'] += 1
                expected = ask(x)
                if predict(model,dict(x))!=expected:
                    break
            else:
                return dict(status='compiled',model=model)
            rest = dict(x)
            for i,j,table in reversed(plan):
                if i not in rest:
                    continue
                a = rest.pop(i)
                pre = ask(tuple(sorted(rest.items())))
                if table[pre][a]!=expected:
                    assert j is not None and rest
                    need = set(rest)|{j}
                    conflicts[i].append(sum(1<<s for s in need))
                    history.append(dict(order=[p for p,_,_ in plan],test=x,
                                        i=i,j=j,need=sorted(need),pre=pre,answer=expected))
                    if mode=='live':
                        pattern = [v for _,v in x]
                        key = str(len(pattern))
                        bank[key] = [pattern]+[p for p in bank.get(key,[]) if p!=pattern]
                    if mode=='fixed':
                        return dict(status='rejected')
                    break
                expected = pre
            else:
                raise AssertionError('bad prediction has no failed step')

    try:
        result = learn()
    except Cap:
        result = dict(status='cap')
    result.update(history=history,work=work)
    return result
