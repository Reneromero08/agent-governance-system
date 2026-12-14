"""Check the sealed follow-up, the price of a rank repair and a clean-state oracle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repair241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from flint import ctx
from bound235 import load,pins
from companion241 import PLAN
from screen241 import rows,decide,SRC as base
from match240 import prepare,assess
from inspect240 import columns,validate
from forecast241 import triples,pool,P,parity
from forecast240 import ARMS
from binding239 import xmap
from select240 import alphabet
from peel227 import lock,digest,mode,save,encoded,need

SRC = (*base,"screen241.json","second241.json","repair241.py")


def buckets(links):
    out = {}
    for p,seq in links:
        for w in seq:
            a = xmap(p,w[0])
            bit,y = alphabet(p,w[0])
            need(bit==parity(a),"Parity label")
            for tag,record in (("split",(bit,y)),("full",(a,y)),("plus",(bit,P[a][0],y))):
                out.setdefault(tag,{}).setdefault(record,set()).add(p)
    return out


def oracle(indices,data,refs):
    # Match each observed x rank to a clean state indexed by its observed y rank.
    # No labels enter the purchase or the decoder. This diagnostic runs after grading.
    x,y = data[2:4]
    a = sorted(indices,key=lambda i:sum(x[i]))
    b = sorted(indices,key=lambda i:sum(y[i]))
    need(len(set(sum(x[i]) for i in a))==len(set(sum(y[i]) for i in b))==3,"Tied ranks")
    margins = [[min(refs[k][0][0]-x[i][0],x[i][1]-refs[k][0][1]) for k in b] for i in a]
    allowed = [[min(refs[k][0][1]-x[i][0],x[i][1]-refs[k][0][0]) for k in b] for i in a]
    fits = lambda d:[p for p,m in enumerate(P) if all(d[i][j]>=0 for i,j in enumerate(m))]
    return dict(margins=margins,guaranteed=fits(margins),possible=fits(allowed),
                true_link=P.index(tuple(b.index(i) for i in a)))


def grade(g,stress,old,seed):
    menu = ARMS["wide"]
    source,refs = rows(g,True),pool(g)
    data = columns(source,menu,stress)
    margins = validate(data,refs)
    triggered = set(old["buys"])
    detail = {}
    unresolved,actual,sign = [],[],[]
    for i,t in enumerate(triples(g)):
        if i not in triggered:
            continue
        before = old["details"][str(i)]
        need(list(t)==before["triple"],"Index mismatch")
        tag = g+str(i)
        b,z = prepare([source[k] for k in t],tag,seed,menu,stress)
        first = assess(seed,tag,b,z[:1])
        need(encoded(first)==encoded(before["report"]),"Changed first probe")
        after = assess(seed,tag,b,z)
        need(set((p,w[0]) for p,seq in after["links"] for w in seq)<=
             set((p,w[0]) for p,seq in first["links"] for w in seq),"Added a link")
        ties = decide(after["links"])
        if ties:
            unresolved.append(i)
        if "split" in after["misses"]:
            actual.append(i)
        if not after["direction"]:
            sign.append(i)
        sizes = {k:max(map(len,v.values())) for k,v in buckets(after["links"]).items()}
        need(sizes["plus"]==sizes["full"]==1,"Failed extra rank repair")
        need((sizes["split"]>1)==bool(ties),"Tie mismatch")
        fixed = oracle(t,data,refs)
        sent = after["sent"]
        known = [p for p,seq in after["links"] if tuple(sent) in map(tuple,seq)]
        need(fixed["true_link"]==after["p"] and after["p"] in fixed["guaranteed"] and
             set(fixed["guaranteed"])<=set(known),"Lost oracle link")
        detail[i] = dict(oracle=fixed,ties=ties,report=after,largest=sizes)
        print(g,stress,i,"remaining",sizes["split"],"sent tie",i in actual,
              "oracle",fixed["guaranteed"],fixed["possible"],flush=True)
    need(triggered==set(detail),"Missing purchase")
    return dict(n=old["n"],probes=old["n"]+len(triggered),slack=margins,details=detail,
                unresolved=unresolved,actual=actual,open_sign=sorted((set(old["sign"])-triggered)|set(sign)))


def run(write):
    ctx.threads,ctx.prec = 1,192
    seed = digest(lock(PLAN))
    lock("screen241.json")
    d = load("screen241.json")["results"]
    out = {k:grade(k.removesuffix("_stress"),k.endswith("_stress"),r,seed) for k,r in d.items()}
    save("repair241.json",encoded(dict(inputs=pins(*SRC),results=out)),write)


if __name__=="__main__":
    run(mode())
