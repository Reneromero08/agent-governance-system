"""Audit universal predicates and replay their proof ancestry.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from climb import swap, matches, Bank


def other(mask,s):
    # A second satisfying permutation exists iff there is an alternating cycle.
    for i in range(len(s)):
        todo=[(i,[i])]
        visited={i}
        for a,path in todo:
            for j,v in enumerate(s):
                if j==a or not (mask[a] & (1<<v)):
                    continue
                if j==i:
                    z=list(s)
                    for start,end in zip(path,path[1:]+[i]):
                        z[start]=s[end]
                    assert matches(mask,z) and tuple(z)!=s
                    return tuple(z)
                if j not in visited:
                    todo.append((j,path+[j]))
                    visited.add(j)
    return None


def verify(g,ledger):
    bank=Bank(g)
    proofs=[]
    steps=0
    byid=[row for row in ledger['log'] if row[4]>row[3]]
    assert len(byid)==len(ledger['rules'])
    for index,rule in enumerate(ledger['rules']):
        s,mask,k=rule['state'],rule['mask'],rule['gain']
        src=rule['source']
        b=s.index(g.p)
        assert mask[b]==1<<g.p and matches(mask,s) and not matches(mask,g.goal)
        assert byid[index]==(s,src,index,bank.value(s)[0],k)
        assert index==len(bank.rules)
        if src is not None:
            assert src<index and any(swap(s,b,c)==bank.rules[src]['state'] for _,c in g.edges[b])
        exact=[]
        alternate=[]
        proof_depth=1
        for (_,c),j in zip(g.edges[b],rule['parents'],strict=True):
            y=swap(s,b,c)
            slack=1+g.base(y)-g.base(s)
            exact.append(slack+bank.value(y)[0])
            alternate.append(slack+bank.value(y,src)[0])
            prior=0
            if j is not None:
                assert 0<=j<index
                old=bank.rules[j]
                prior=old['gain']
                proof_depth=max(proof_depth,1+proofs[j]['depth'])
                # Every possible successor mask must imply its claimed parent.
                image=list(mask)
                image[b],image[c]=image[c],image[b]
                assert all((allowed & ~need)==0 for allowed,need in zip(image,old['mask']))
            for t in g.goal:
                if t!=g.p and mask[c] & (1<<t):
                    assert 1+g.dist[t][b]-g.dist[t][c]+prior>=k
                    steps+=1
        assert min(exact)==k and bank.value(s)[0]<k
        alt=other(mask,s)
        chain=[index] if alt else []
        if alt and min(alternate)<k and src is not None:
            assert src in rule['parents']
            chain=proofs[src]['chain']+[index]
        proofs.append(dict(depth=proof_depth,other=alt,chain=chain,without=min(alternate)))
        bank.add(rule)
    chain=max((p['chain'] for p in proofs),key=len,default=[])
    blocked=set(chain[:1])
    for i,r in enumerate(bank.rules):
        if blocked.intersection(r['parents']):
            blocked.add(i)
    return dict(proofs=proofs,chain=chain,blocked=sorted(blocked),checks=steps)


def headless(g,bank,proof):
    blocked=set(proof['blocked'])
    kept=[r for i,r in enumerate(bank.rules) if i not in blocked]
    return Bank(g,kept)
