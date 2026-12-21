"""Compile disagreements between surviving plans into sensor experiments.

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B audit_duel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise
"""
from collections import Counter
from itertools import product,combinations


def simulate(q,x,y,work):
    # Consider x last versus y last after a shared prefix.
    for z,a,b in product(range(q),repeat=3):
        work['virtual'] += 1
        i = x[y[z*q+b]*q+a]
        j = y[x[z*q+a]*q+b]
        if i!=j:
            return [z,a,b,i,j]
    return []


def learn(n,q,read,bank,fixed=False):
    work = Counter()
    paid = []
    values = {}
    def query(point):
        key = tuple(sorted((i,v) for i,v in point if v))
        assert len(key)<=3
        if key not in values:
            if len(values)>=100000:
                raise RuntimeError('measurement cap')
            values[key] = read(key)
            paid.append([key,values[key]])
            work['support'+str(len(key))] += 1
            work['active'] += len(key)
        return values[key]

    base = query([])
    names = list(range(q))
    names[0],names[base] = base,0
    single = [[names[query([(i,a)])] for a in range(q)] for i in range(n)]
    assert all(sorted(row)==list(range(q)) for row in single)
    inv = [[row.index(a) for a in range(q)] for row in single]
    pairs = {}
    for j,i in combinations(range(n),2):
        t = [names[query([(j,inv[j][z]),(i,inv[i][a])])]
             for z,a in product(range(q),repeat=2)]
        pairs[j,i] = t
        pairs[i,j] = [t[a*q+z] for z,a in product(range(q),repeat=2)]

    pending = list(range(n))
    trace,steps = [],[]
    while len(pending)>1:
        choices = {}
        for i in pending:
            table = None
            for j in pending:
                if i==j:
                    continue
                work['row_tests'] += 1
                if table is not None and pairs[j,i]!=table:
                    break
                table = pairs[j,i]
            else:
                choices[i] = table
        entry = dict(candidates=list(choices),events=[])
        while len(choices)>1 and len(pending)>2:
            i,j = list(choices)[:2]
            x,y = choices[i],choices[j]
            token = bytes(x+y).hex()
            work['duels'] += 1
            if bank is not None and token in bank:
                witness = bank[token]
                work['reuse'] += 1
            else:
                witness = simulate(q,x,y,work)
                if bank is not None:
                    bank[token] = witness
            if not witness:
                entry['events'].append([i,j])
                break
            z,a,b,pi,pj = witness
            if fixed:
                z = a = b = 1
                pi = x[y[q+1]*q+1]
                pj = y[x[q+1]*q+1]
                if pi==pj:
                    return dict(paid=paid,work=dict(work),trace=trace,program=None)
            k = next(k for k in pending if k!=i and k!=j)
            value = names[query([(k,inv[k][z]),(i,inv[i][a]),(j,inv[j][b])])]
            entry['events'].append([i,j,k,z,a,b,pi,pj,value])
            if pi!=value:
                del choices[i]
            if pj!=value:
                del choices[j]
        entry['menu'] = list(choices)
        trace.append(entry)
        if not choices:
            return dict(paid=paid,work=dict(work),trace=trace,program=None)
        last = min(choices)
        steps.append([last,choices[last]])
        pending.remove(last)
    steps.append([pending[0],list(range(q))*q])
    return dict(paid=paid,trace=trace,work=dict(work),
                program=dict(names=names,single=single,steps=steps[::-1]))


def predict(program,x):
    q = len(program['names'])
    z = 0
    for i,t in program['steps']:
        z = t[z*q+program['single'][i][x[i]]]
    return program['names'][z]


def legal(program,subset):
    # The program is an existence witness on every restriction.
    if len(subset)<=2:
        return sorted(subset)
    q = len(program['names'])
    steps = [(i,t) for i,t in program['steps'] if i in subset]
    out = [steps[-1][0]]
    for pos,(i,t) in enumerate(steps[:-1]):
        # In the first position only the following step pins the candidate.
        later = steps[pos+1][1]
        dual = [later[a*q+b] for b,a in product(range(q),repeat=2)]
        if pos and t!=dual:
            continue
        if any(u!=later for _,u in steps[pos+2:]):
            continue
        if all(dual[dual[a*q+b]*q+c]==dual[a*q+dual[b*q+c]]
               for a,b,c in product(range(q),repeat=3)):
            out.append(i)
    return sorted(out)


def accepts(program,order):
    n = len(program['steps'])
    if sorted(order)!=list(range(n)):
        return False
    return all(order[k-1] in legal(program,set(order[:k])) for k in range(n,2,-1))
