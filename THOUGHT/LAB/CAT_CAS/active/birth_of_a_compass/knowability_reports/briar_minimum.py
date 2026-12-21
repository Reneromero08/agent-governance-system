"""Post-run disjoint alternatives, exact hindsight costs and orbit restriction.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B briar_minimum.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
from itertools import combinations
from pathlib import Path
import json

from briar_check import ends,branch,direct
from briar_school import School,iterate


def census(n):
    school = School(n)
    comparisons = 0
    # All possible orders of additional readings with advance knowledge of f.
    for j,f in enumerate(school.fs):
        cuts = [obs[f[q]] for q,obs in enumerate(school.obs)]
        for x in range(school.u+1):
            @cache
            def optimum(t):
                a,b = school.end[t][x]
                if a==b:
                    return 0
                return 1+min(optimum(t&c) for c in cuts if t&c!=t)
            for t in school.logs:
                if t>>j&1:
                    state = t
                    spent = 0
                    while True:
                        lo,hi = school.end[state][x]
                        if lo==hi:
                            break
                        assert state&cuts[lo]!=state
                        state &= cuts[lo]
                        spent += 1
                    assert lo==iterate(f,x) and spent==optimum(t)
                    comparisons += 1
            optimum.cache_clear()
    return comparisons


def verify(page):
    n = page['n']
    u = (1<<n)-1
    def f(x):
        if page['pairs']:
            return branch(page['pairs'],x)
        y = x
        for guard,output in page['rules']:
            if guard&x==guard:
                y |= output
        return y
    prior = []
    totals = [0,0]
    changed = []
    for j,(s,r) in enumerate(zip(page['seeds'],page['requests'],strict=True)):
        z,path,paid = r['live']
        assert len(path)==paid
        log = prior.copy()
        last = s
        for k,(a,b,_,q,y) in enumerate(path):
            assert ends(u,log,s)==(a,b) and q==a and y==f(q)
            assert last&a==last and a&z==a and a!=b
            if a!=z:
                # Clip outputs inside this set. Every later set contains F(a).
                assert y&~a
                assert all((x&~a) or not (reply&~a) for x,reply in prior)
                assert all(y&~nextrow[0]==0 for nextrow in path[k+1:])
                last = y
                totals[0] += 1
            else:
                # Add one bit above z. Its absence cannot have been proved.
                both = u
                for x,reply in prior:
                    if x&z==z:
                        both &= reply
                assert y==z and both&~z and k+1==len(path)
                totals[1] += 1
            log.append([q,y])
        assert ends(u,log,s)==(z,z)
        orbit = r['literal'][1]
        if any(row[3] not in orbit for row in path):
            paid_orbit = dict(page['log']['literal'])
            assert all(f(x)==paid_orbit[x] for x in orbit)
            def settles(batch):
                return ends(u,prior+[(x,paid_orbit[x]) for x in batch],s)==(z,z)
            minimum = next(k for k in range(len(orbit)+1)
                           if any(settles(b) for b in combinations(orbit,k)))
            changed.append((j+1,paid,minimum))
        prior = log
    assert prior==page['log']['live']
    return totals,changed


def intervention(page):
    # Post-hoc witness. Replan job five under all subsets of earlier logs.
    n = page['n']
    assert n==32
    def read(x):
        y = x
        for a,b in page['rules']:
            if x&a==a:
                y |= b
        return y
    job = page['requests'][4]
    x = job['literal'][1][2]
    t = job['live'][1][2][3]
    assert t==x|(1<<9)|(1<<19)
    assert read(t)&~read(x)==1<<11
    for mask in range(16):
        past = [row[3:] for i,r in enumerate(page['requests'][:4])
                if mask>>i&1 for row in r['live'][1]]
        z,path = direct((1<<n)-1,past,page['seeds'][4],read)
        assert z==job['live'][0]
        kept = [i+1 for i in range(4) if mask>>i&1]
        fresh,prices = [],[]
        for j in kept+[5]:
            outcome,replanned = direct((1<<n)-1,fresh,page['seeds'][j-1],read)
            assert outcome==page['requests'][j-1]['live'][0]
            prices.append(len(replanned))
        print('kept',kept,'new probes',len(path),'uses constructed state',
              any(q==t for _,_,_,q,_ in path),'rebuilt costs',prices)


def main():
    for n in (1,2,3):
        print('hindsight',n,census(n))
    sites = json.loads(Path(__file__).with_name('briar_stream.json').read_bytes())['sites']
    for i,site in enumerate(sites):
        print('site, escape and stop tests, changed (job, live, orbit)',i+1,*verify(site))
    intervention(sites[4])


if __name__=='__main__':
    assert __debug__
    main()
