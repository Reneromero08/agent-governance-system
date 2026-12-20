"""Reader 86 integral extended to erasure and exact rational marginal values.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, public stakes and shared budget, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run87.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, allocate a shared memory by prospective repair loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from fractions import Fraction
from functools import lru_cache
from math import comb,lcm
from random import Random
from reader82 import FAIL,BITS,MASKS

ORDER = (1,0,2)
MERGES = ((0,1),(1,3),(0,3))


def encode(code,h):
    return (h//2,h%2,int(h==1),0,h)[code]


def planner(rows,role):
    x,base = rows[0]
    rng = Random(860000+x)
    locations = []
    for d in (3,5):
        locations += rng.sample([z for z in range(256) if (z^x).bit_count()==d and
                                 all((z^v).bit_count()>1 for v,_ in rows)],2)
    fits = []
    for j in range(6):
        terms = []
        for m in MASKS:
            cells = {v&m:y[j] for v,y in rows}
            if all(cells[v&m]==y[j] for v,y in rows):
                terms.append((m,cells,(280//comb(8,m.bit_count())) << (9-len(cells))))
        fits.append(terms)
    total = [sum(w for _,_,w in f) for f in fits]
    common = lcm(*total)
    weights = (7,1) if role==0 else (1,7)

    @lru_cache(None)
    def projected(j,a,h,z):
        # a=-1 denotes an unrelated future guard. Two possible new readings.
        evidence = 0
        scalar = [0,0]
        vector = [[0]*8 for _ in range(2)]
        for m,known,w in fits[j]:
            cells = known
            if a>=0:
                k = (x^(1<<a))&m
                v = base[j]^h
                if k in cells:
                    if cells[k]!=v:
                        continue
                else:
                    w //= 2
                    cells = dict(cells)
                    cells[k] = v
            evidence += w
            key = z&m
            if key in cells:
                possible = (cells[key],)
            else:
                possible = (0,1)
                w //= 2
            for r in possible:
                scalar[r] += w
                dest = vector[r]
                desired = r ^ int(a>=0)
                for i in BITS:
                    k = (z^(1<<i))&m
                    if k==key:
                        dest[i] += w*(desired==r)
                    elif k in cells:
                        dest[i] += w*(desired==cells[k])
                    else:
                        dest[i] += w//2
        if sum(scalar)!=evidence:
            raise ValueError("new readings do not partition source evidence")
        return evidence,scalar,vector

    def choose(t,g,a):
        costs = [0,0,0,0]
        prior = None
        for z in locations:
            pair = [[projected(j,a,b,z) for b in (0,1)] for j in (t,g)]
            # Evidence is measured before conditioning on the hypothetical row.
            current = {h:pair[0][h//2][0]*pair[1][h%2][0] for h in FAIL}
            if prior is not None and prior!=current:
                raise ValueError("location changed source masses")
            prior = current
            for k in range(6):
                if k in (t,g):
                    continue
                _,_,stable = projected(k,-1,0,z)
                for r in (0,1):
                    active,other = pair[r],pair[1-r]
                    weight = weights[r]*(common//total[k])
                    # If merged patterns agree on the reused lamp the
                    # other lamp contributes just a common scale per branch.
                    for origin in (0,1):
                        for guard in stable:
                            p,q = [[v*s for v,s in zip(m[2][origin],guard)] for m in active]
                            P,Q = max(p),max(q)
                            if not P or not Q or any(v==P and u==Q for v,u in zip(p,q)):
                                continue
                            for obs in (0,1):
                                left,right = other[0][1][obs],other[1][1][obs]
                                for code,L,R in ((1,right,right),(2,left,right),(3,left+right,right)) if r==0 else (
                                                  (0,left,left),(2,left,right),(3,left,left+right)):
                                    if L and R:
                                        loss = P*L+Q*R-max(v*L+u*R for v,u in zip(p,q))
                                        costs[code] += weight*loss
        masses = prior
        F = sum(masses.values())
        upper = [min(masses[i],masses[j])*w for (i,j),w in
                 zip(MERGES,(weights[1],weights[0],8))]
        if not F:
            return (1,Fraction(0),Fraction(0))*2
        p,q,r = (masses[h] for h in FAIL)
        upper.append(weights[0]*min(p+q,r)+weights[1]*min(p,q+r))
        factor = common*len(locations)*4
        if any(not 0<=v<=limit*factor for v,limit in zip(costs,upper)):
            raise ValueError("minority bound")
        def values(v,den):
            i = min(ORDER,key=v.__getitem__)
            if v[0]+v[1]>v[3]:
                raise ValueError("diminishing returns")
            return i,Fraction(v[3],den),Fraction(v[i],den)
        return values(costs,8*F*factor)+values(upper,8*F)
    return choose
