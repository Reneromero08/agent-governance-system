"""Check the surviving rules against every challenge after evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
"""
from itertools import product
import numpy as np
from ceiling import BASE,SELECTION,RESULTS,analyze,checked,pair,Random
import json
import sys


def response_table(world):
    # Where two rows share both context and answer, every available
    # response is identical. Concatenations preserve that equality.
    roles = world.roles
    i,j = np.triu_indices(len(roles),1)
    g,y = np.asarray(roles).T
    same = g[i]==g[j]
    copies = same & (y[i]==y[j])
    cols = np.asarray([[x==c[0] for x in c] for c in world.decks])
    bits = cols[:,i]!=cols[:,j]
    require(copies.any() and not bits[:,copies].any(),"Copies separated")
    def counts(b):
        return np.stack([b.sum(axis=-1),b[...,same].sum(axis=-1)],axis=-1)
    return counts(bits),counts(bits[:,None,:]|bits[None,:,:])


def require(ok,message):
    if not ok:
        raise ValueError(message)


def audit():
    picks = checked("choices.holo",SELECTION)["geometry"]["coordinates"]["data"]
    strategy = checked("strategy.holo",picks["strategy"])["geometry"]["coordinates"]["data"]
    measured = checked("results.json",RESULTS)
    syntax = strategy["family"]
    words = list(product((-1,0,1),(-1,0,1),(-1,0,1),(-1,0,1,2)))
    def normal(guard):
        q,k,r = guard
        x,y,z,e = words[q]
        return x,y,k*(1<<(e+1)),r
    coeff = np.asarray(list(map(normal,syntax)))
    monomials,lookup = np.unique(coeff[:,:2],axis=0,return_inverse=True)
    full = np.ones(len(syntax),dtype=bool)
    live = {arm:full.copy() for arm in measured["rivals"]}
    stages = []
    for level,size in enumerate(((2,0),(6,7),(12,13))):
        for idx in range(64):
            item = picks["rows"][level*64+idx]
            seed = item["seed"]
            menus = pair(seed,*size)
            ref = [analyze(w) for w in menus]
            tables = [response_table(w) for w in menus]
            rng = Random(33700000+seed)
            actions = []
            for k,w in enumerate(menus):
                for _ in range(24):
                    n = len(w.decks)
                    actions.append((k,[rng.randrange(n) for j in range(rng.randint(3,n+2))]))
            rng.shuffle(actions)
            for pos,(k,ids) in enumerate(actions):
                choice,won,hit = ref[k](ids)
                a,b = tables[k]
                u,v = np.triu_indices(len(ids),1)
                seq = np.asarray(ids)
                best1 = (a[seq]@monomials.T).max(axis=0)[lookup]
                best2 = (b[seq[u],seq[v]]@monomials.T).max(axis=0)[lookup]
                votes = (32*best2>coeff[:,2]*best1)^coeff[:,3]
                keep = np.asarray(won,dtype=bool)[votes] if any(won) else np.ones_like(full)
                full &= keep
                for arm,t in item["selected"].items():
                    if t==pos:
                        live[arm] &= keep
                        report = measured["groups"][level][idx]
                        require(report["results"][arm]["removed"]==int((~keep).sum()) and
                                report["remaining"][arm]==int(live[arm].sum()),"Elimination drift")
        stages.append(int(full.sum()))
    def size_of(mask):
        active = [p for p,x in zip(syntax,mask,strict=True) if x]
        return [len(active),len(set(map(normal,active)))]
    out = {}
    for arm,mask in live.items():
        require([p for p,x in zip(syntax,mask,strict=True) if x]==measured["rivals"][arm],
                "Wrong retained family")
        out[arm] = size_of(mask)
    out["union_of_arms"] = size_of(np.logical_and.reduce(list(live.values())))
    out["all_proposals"] = size_of(full)
    out["pool_remaining_by_level"] = stages
    out["keys_after_all"] = sorted(set(normal(p) for p,x in zip(syntax,full,strict=True) if x))
    return out


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"Use record or check")
    output = json.dumps(audit(),sort_keys=True,indent=2)+"\n"
    print(json.loads(output))
    path = BASE/"aliases.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("x") as out:
            out.write(output)
    require(path.read_text()==output,"Changed diagnostic")
