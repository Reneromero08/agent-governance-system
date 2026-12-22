"""Keep complementary priorities and compose the partial computations they nominate.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_archive.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve complementary heuristics and recombine surviving computations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from random import Random
import numpy as np

from byte_induction import BASE,leaves,run
from search_policy import priority
from search_practice import fitness


def coverage(slate):
    pool = set().union(*(r['hits'] for r in slate))
    chosen = [min(slate,key=fitness)]
    while True:
        pool.difference_update(chosen[-1]['hits'])
        if not pool:
            break
        chosen.append(max(slate,key=lambda r:len(pool.intersection(r['hits']))))
    assert len(chosen)==3
    return dict(rules=[r['rule'] for r in chosen]+['corr'],
                coverage=[r['hits'] for r in chosen])


def menus(archive,slate):
    rules = archive['rules']
    top = sorted(slate,key=fitness)[:3]
    sham = Random(98120).sample(slate,3)
    return dict(live=rules,reverse=rules,cut=rules,remove=[rules[0],'corr'],
                hand=['e','corr'],top=[r['rule'] for r in top]+['corr'],
                sham=[r['rule'] for r in sham]+['corr'],
                **{f's{i}':[r['rule']] for i,r in enumerate(slate)},corr=['corr'])


def expand(t,lib):
    if isinstance(t,str):
        return t
    mask,op,left,right = t
    return lib[op].translate(str.maketrans({'a':expand(left,lib),'b':expand(right,lib)}))


def solve(x,y,rules,macro,cut=False):
    lib = [BASE,macro]
    # Each node holds a vector, expanded size and tree with current nomination bits.
    roots = [(v,0,p) for p,v in leaves(x)]
    permanent = {v.tobytes() for v,_,_ in roots}
    beam = []
    cost = calls = peak = excluded = 0
    def finish(tree=None):
        return dict(tree=tree,code=expand(tree,lib) if tree else None,cost=cost,
                    calls=calls,peak=peak,rounds=step,excluded=excluded)
    step = 0
    for z,_,p in roots:
        if np.array_equal(z,y):
            return finish(p)
    for step in range(1,7):
        pool = roots+beam
        values = np.stack([t[0] for t in pool])
        sizes = np.array([t[1] for t in pool])
        i,j = np.indices((len(pool),len(pool))).reshape(2,-1)
        if cut:
            masks = np.array([-1]*len(roots)+[t[2][0] for t in beam])
            keep = (masks[i]&masks[j])!=0
            excluded += int((~keep).sum())
            i,j = i[keep],j[keep]
        results = [values[len(roots):]]
        lengths = [sizes[len(roots):]]
        for m in lib:
            cost += len(i)*m.count('-')
            results.append(run(m,(values[i],values[j])))
            lengths.append(m.count('-')+sizes[i]*m.count('a')+sizes[j]*m.count('b'))
        data = np.vstack(results)
        size = np.concatenate(lengths)

        def unpack(index,mask):
            if index<len(beam):
                return [mask,*beam[index][2][1:]]
            op,k = divmod(int(index)-len(beam),len(i))
            return [mask,op,pool[i[k]][2],pool[j[k]][2]]

        # Stable smallest-first traversal leaves the first minimal representative.
        distinct = {}
        for idx in size.argsort(kind='stable'):
            if size[idx]>256:
                break
            key = data[idx].tobytes()
            if key not in permanent:
                distinct.setdefault(key,int(idx))
        if not distinct:
            return finish()
        ids = np.array(sorted(distinct.values()))
        z = data[ids]
        err = np.abs(z-y).sum(axis=1)
        exact = np.flatnonzero(err==0)
        if len(exact):
            return finish(unpack(ids[exact[0]],0))
        chosen = {}
        for bit,rule in enumerate(rules):
            score = priority(rule,z,y,err,size[ids],None)
            calls += len(z)
            for k in np.lexsort((ids,size[ids],score))[:32//len(rules)]:
                idx = ids[k]
                chosen[idx] = chosen.get(idx,0) | (1<<bit)
        new = [(data[k].copy(),int(size[k]),unpack(k,chosen[k])) for k in sorted(chosen)]
        peak = max(peak,len(new))
        if [t[2] for t in beam]==[t[2] for t in new]:
            break
        beam = new
    return finish()
