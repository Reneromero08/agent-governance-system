"""Measure gas-side requests for a second probe, independent of predicted warnings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh screen242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
from itertools import combinations,product
from flint import ctx
from bound235 import load,pins
from common236 import feasible,overlap
from forecast240 import ARMS
from forecast241 import C,B,T,H,Y,P,parity,lifts,pool
from forecast242 import PLAN,SIZES,triples
from inspect240 import columns,validate
from read235 import reverse
from match240 import prepare,assess
from screen241 import rows,decide,SRC as BASE
from peel227 import need,lock,mode,save,encoded,digest

SRC = (*BASE,PLAN,"forecast242.py","forecast242.json","gas242.json","companion242.json",
       "screen242.py","screen241.py","first241.json","companion241.json","forecast241.py",
       "low_cosine239.json","high_cosine239.json","companion240.json","select240.py")


def source(g):
    gas = [r[:16]+[0]*4+r[16:] for r in load("gas242.json")["lifts"]]
    refs = lifts(load("companion242.json")["rows"])
    if g=="mixed":
        gas = rows("mixed")+gas
        refs = pool("mixed")+refs
    need(len(gas)==len(refs)==(66 if g=="new" else 152),"Panel size")
    return gas,refs


def near(data):
    # Two x packets sharing a common y and pilot must both touch one
    # interval of width at most twice B/C. Use actual x box endpoints.
    x,y,z = data[2:]
    need(all(0<=b-a<=2*H for a,b in x) and all(0<=b-a<=2*Y for a,b in y),"Widths")
    need(all(len(w)==1 and w[0][0]==C and w[0][2]-w[0][1]==2*(B-T*Y) for w in z),"Strip")
    need(all(len({sum(iv) for iv in rows})==len(x) for rows in (x,y)) and
         len({w[0][1] for w in z})==len(x),"Rank tie")
    return {(i,j) for i,j in combinations(range(len(x)),2)
            if C*(max(x[i][0],x[j][0])-min(x[i][1],x[j][1]))<=2*B}


def packet_check(t,data):
    # Rebuild in source order, without the shuffle, clipping before testing.
    # A link p matches x to y and a permutation u sends y to pilot.
    ax,ay,x,y,z = data
    def permits(i,j,k,l,rev):
        a,b = ax[t[l]],ay[t[l]]
        if rev:
            a,b = reverse(a),reverse(b)
        s,v = overlap(x[t[i]],a),overlap(y[t[j]],b)
        return s[0]<=s[1] and v[0]<=v[1] and feasible(s,v,z[t[k]])
    I = range(3)
    allowed = {(i,j,k,r):{l for l in I if permits(i,j,k,l,r)}
               for i,j,k,r in product(I,I,I,(0,1))}
    tie,actual = False,False
    for u in P:
        links = [q for q,p in enumerate(P) if any(
            all(m[i] in allowed[i,p[i],u[p[i]],r] for i in I)
            for m,r in product(P,(0,1)))]
        if u==P[0]:
            need(0 in links,"True assignment")
            actual = any(q and parity(q)==0 for q in links)
        tie |= len(links)>len(set(map(parity,links)))
    return tie,actual


def scan(g,stress,seed):
    gas,refs = source(g)
    data = columns(gas,ARMS["single"],stress)
    slack = validate(data,refs)
    edges = near(data)
    selected,detail,actual,sign = [],{},[],[]
    for i,t in enumerate(triples(g)):
        if not all(p in edges for p in combinations(t,2)):
            continue
        selected.append(i)
        key = g+str(i)
        base,paid = prepare([gas[j] for j in t],key,seed,(7,),stress)
        r = assess(seed,key,base,paid)
        flag = bool(decide(r["links"]))
        hit = "split" in r["misses"]
        need((flag,hit)==packet_check(t,data) and flag==("split" in r["failures"]),"Cross-check")
        if hit:
            actual.append(i)
        if flag:
            detail[i] = dict(triple=t,report=r)
        if not r["direction"]:
            sign.append(i)
    need(i+1==SIZES[g],"Census")
    print(g,stress,i+1,len(selected),len(detail),"actual",len(actual),"sign",len(sign),flush=True)
    return dict(n=i+1,slack=slack,selected=selected,buys=list(detail),actual=actual,
                open_sign_on_selected=sign,details=detail)


def run(write):
    ctx.prec,ctx.threads = 192,1
    seed = digest(lock(PLAN))
    results = {g+("_stress" if s else ""):scan(g,s,seed)
               for s,g in product((False,True),SIZES)}
    save("screen242.json",encoded(dict(inputs=pins(*SRC),results=results)),write)


if __name__=="__main__":
    run(mode())
