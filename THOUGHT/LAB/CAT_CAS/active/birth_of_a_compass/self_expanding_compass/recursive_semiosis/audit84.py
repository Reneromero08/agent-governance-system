"""Independent extension counts, disjointness and actual guarded outcomes.

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from functools import lru_cache
from itertools import permutations
import json
from math import comb
from random import Random
from run84 import HERE, BANKS, ARMS, check, scene


def extensions(w,seen):
    @lru_cache(None)
    def fits(j):
        ans = []
        for mask in range(1,256):
            n = mask.bit_count()
            if n>4:
                continue
            pairs = {(mask&x,w[x][j]) for x in seen}
            if len(dict(pairs))==len(pairs):
                ans.append((mask,dict(pairs),280//comb(8,n)))
        return ans

    @lru_cache(None)
    def count(j,extra):
        total = 0
        for m,table,prior in fits(j):
            cells = table.copy()
            for x,v in extra:
                if cells.setdefault(x&m,v)!=v:
                    break
            else:
                total += prior << (9-len(cells))
        return total
    return count


def audit(name,start,distance,sources,logs,ledger):
    records = iter(logs)
    c = Counter()
    for seed in range(start,start+256):
        w,order = scene(seed)
        x = order[0]
        neighbors = [x^(1<<i) for i in range(8)]
        seen = [y for y in order if y not in neighbors][:6]
        z = next(y for y in order if (x^y).bit_count()==distance and
                 all((y^r).bit_count()>=2 for r in seen))
        dest = [z^(1<<i) for i in range(8)]
        check(set(seen+neighbors).isdisjoint(dest+[z]))
        mass = extensions(w,seen+[z])
        for t,g in permutations(range(6),2):
            a,h = next(sources)
            u = neighbors[a]
            check(h==2*(w[u][t]!=w[x][t])+(w[u][g]!=w[x][g]))
            if h==2:
                continue
            row = next(records)
            opts = sorted(set(range(6))-{t,g})
            Random(100*seed+6*t+g).shuffle(opts)
            k,j = opts[:2]
            check(row[:8]==[seed,t,g,a,h,z,k,j])
            actions,results,null,control = row[8:]
            # For each destination, count every extension minus the
            # excluded source-success branch to obtain failure-only scores.
            total = mass(t,())
            moved = mass(t,((u,1-w[x][t]),))
            check((moved if h//2 else total-moved)>0)
            compressed,erased,binary,disjoint = [],[],[],[]
            for y in dest:
                guard = mass(k,((y,w[z][k]),))
                dest_obs = ((y,1-w[z][g]),)
                either = mass(g,dest_obs)
                unchanged = mass(g,dest_obs+((u,w[x][g]),))
                compressed.append(guard*(either-unchanged if h%2 else unchanged))
                erased.append(guard*either)
                binary.append(guard*(total*either-moved*unchanged))
                disjoint.append(guard*mass(j,((y,1-w[z][j]),)))
            bit = compressed.index(max(compressed))
            rule = a if h%2 else max((i for i in range(8) if i!=a),key=erased.__getitem__)
            check(actions==[bit,bit,binary.index(max(binary)),erased.index(max(erased)),a,rule])
            check(null==control==disjoint.index(max(disjoint)))
            wins = [int(w[dest[i]][g]!=w[z][g] and w[dest[i]][k]==w[z][k]) for i in actions]
            check(wins==results)
            for arm,win in zip(ARMS,wins,strict=True):
                c[arm]+=win
                c["gain_"+arm]+=int(wins[0]>win)
                c["harm_"+arm]+=int(wins[0]<win)
            c.update(failures=1,transfer=int(wins[0] and not any(wins[2:])))
            if wins[0] and not any(wins[2:]) and c["transfer"]==1:
                print("first witness",row,"source",x,"effects",
                      [(w[y][g]^w[z][g],w[y][k]^w[z][k]) for y in dest],flush=True)
        mass.cache_clear()
    check(next(records,None) is None and all(ledger[key]==v for key,v in c.items()))
    print(name,c,flush=True)


if __name__=="__main__":
    sources = iter(json.loads((HERE/"source84.json").read_text()))
    logs = json.loads((HERE/"traces84.json").read_text())
    counts = json.loads((HERE/"counts84.json").read_text())
    for (name,start),d in zip(BANKS.items(),(3,5),strict=True):
        audit(name,start,d,sources,logs[name],counts[name])
    check(next(sources,None) is None)
