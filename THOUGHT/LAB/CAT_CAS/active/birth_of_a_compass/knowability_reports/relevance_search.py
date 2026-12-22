"""Pinned 038 branching with a single optional partition priority and adjustable width.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_relevance.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize contextual measurements after a failed scalar search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import numpy as np
from byte_induction import BASE,leaves,run
from archive_beam import expand
from search_policy import priority
from relevance_codes import grid_index


def restart(x,y,macro,codes,width=32):
    order = grid_index(x)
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
        score = priority('corr',z,y,err,size[ids],None)
        calls += len(z)
        if codes:
            grid = np.ascontiguousarray(z[:,order])
            preferred = np.fromiter((v.tobytes() in codes for v in grid),bool,len(z))
            score = score-2*preferred
        chosen = {ids[k]:1 for k in np.lexsort((ids,size[ids],score))[:width]}
        new = [(data[k].copy(),int(size[k]),unpack(k,chosen[k])) for k in sorted(chosen)]
        peak = max(peak,len(new))
        if [t[2] for t in beam]==[t[2] for t in new]:
            break
        beam = new
    return finish()
