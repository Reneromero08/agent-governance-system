"""Decode blind triples, then compare the surviving links with source permutations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh match240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations,product
from flint import ctx

from forecast240 import PLAN,READERS,OPTIONS,ARMS
from gas240 import MENU
from bound235 import load,pins
from read239 import study,truth,byrank
from binding239 import xmap,parity
from certificate239 import FOUR
from pairs239 import raw
from panel234 import hide
from pilot238 import compact
from predict238 import P,coordinate,ticks
from colour238 import ranks
from review238 import band
from peel227 import need,save,mode,digest,lock

SRC = ("match240.py","gas240.json","forecast240.json","gas240.py","forecast240.py",
       "read239.py","binding239.py","certificate239.py","pairs239.py","pilot238.py",
       "low_wave239.json","high_wave239.json","panel234.py","read235.py","read236.py",
       "bound235.json","bound236.json","common236.py","predict238.py","witness236.py",
       "review238.py","colour238.py","peel227.py",PLAN)


def sets(group):
    if group=="new":
        return combinations(range(32),3)
    need(group=="mix","Group")
    return (t for t in combinations(range(64),3) if t[0]<32<=t[2])


def prepare(rows,tag,seed,menu,stress):
    def col(name,n,m):
        values = [v[n:m] for v in rows]
        need(all(len(v)==m-n for v in values),"Missing mixed reading")
        return hide(seed,tag+"."+name,values)
    b = coordinate(col("a",0,8),col("x",8,10),col("y",10,16),READERS,stress)
    paid = []
    for j in menu:
        n = 16+2*MENU.index(j)
        paid.append((j,ticks(col("z"+str(j),n,n+2),OPTIONS[j],stress)))
    return b,paid


def messages(i,z):
    # p maps x to y, u maps y to the first mixed reading.
    u = z[0]
    a = xmap(i,u)
    return dict(none=0,y=z,first=u,split=(parity(a),u),four=(FOUR[a],u),
                anchor=(P[a][0],u),direct=parity(i),joint=i)


def decode(options):
    support = {}
    for i,z in options:
        for k,w in messages(i,z).items():
            support.setdefault(k,{}).setdefault(w,set()).add(i)
    return support


def assess(seed,tag,b,paid):
    worlds,links,row = study(b,paid,OPTIONS)
    alternatives = {(n,z) for n,words in row["links"] for z in words}
    support = decode(alternatives)
    # Open the permutation seed only for validation and actual-message grading.
    i,h,sent = truth(seed,tag,b,paid)
    y = ranks([sum(a) for a in b[2]])
    def actual(rows):
        for t,(_,strips) in enumerate(rows):
            for n,(k,z) in enumerate(paid):
                u = sorted(z)[P[sent[n]][y.index(P[i][t])]]
                if strips[n]!=band(OPTIONS[k],u):
                    return False
        return True
    need(any(k==(1,i,h) and actual(r) for k,r in worlds),"Lost true assignment")
    p = byrank(b,i)
    need((p,sent) in alternatives and row["direction"] in (0,1),"True support")
    failures,misses = [],[]
    for k,v in messages(p,sent).items():
        s = support[k]
        need(p in s[v],"Wrong decision")
        if any(len(q)>1 for q in s.values()):
            failures.append(k)
        if len(s[v])>1:
            misses.append(k)
    # Which x ranks collide at identical first y permutations?
    edges = set()
    if len(links)>1:
        for word,targets in support["first"].items():
            for j,l in combinations(sorted(targets),2):
                edges.add(tuple(sorted((xmap(j,word),xmap(l,word)))))
    return dict(sent=sent,p=p,links=row["links"],direction=row["direction"],
                failures=failures,misses=misses,edges=sorted(edges))


def grade(group,rows,seed,key,stress):
    n,uncertain = 0,0
    failed,missed = Counter(),Counter()
    details,edge_witness = {},{}
    checksum = sha256()
    for i,t in enumerate(sets(group)):
        tag = group+str(i)
        b,paid = prepare([rows[j] for j in t],tag,seed,ARMS[key],stress)
        r = assess(seed,tag,b,paid)
        checksum.update(compact(r))
        failed.update(r["failures"])
        missed.update(r["misses"])
        uncertain += int(not r["direction"])
        n += 1
        if "none" in r["failures"]:
            details[i] = r
            for e in r["edges"]:
                edge_witness.setdefault(e,i)
    need(n==(4960 if group=="new" else 31744),"Triple count")
    s = {k:[n-failed[k],n-missed[k]] for k in messages(0,(0,))}
    print(group,key,stress,n,uncertain,s,flush=True)
    return dict(group=group,arm=key,stress=stress,n=n,open_sign=uncertain,scores=s,
                edges=sorted((*e,i) for e,i in edge_witness.items()),
                digest=checksum.hexdigest(),ambiguous=details)


def run(write):
    ctx.threads,ctx.prec = 1,192
    seed = digest(lock(PLAN))
    rows = load("gas240.json")["lifts"]
    records = {k+("_stress" if s else ""):grade("new",rows,seed,k,s)
               for s,k in product((False,True),ARMS)}
    records["mix"] = grade("mix",raw()+rows,seed,"original",False)
    save("match240.json",compact(dict(inputs=pins(*SRC),records=records)),write)


if __name__=="__main__":
    run(mode())
