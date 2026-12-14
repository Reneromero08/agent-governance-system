"""Grade support, predictions, directions and the earlier wrong answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations
from flint import ctx,arb

from grade233 import local
from grade235 import order,reference
from blind236 import SETS,packets
from read236 import UNIT,P,axes,zlist,reduce_signs,ALL
from bound235 import load,pins
from peel227 import save,mode,lock,encoded,digest,need

REG = "8ee56bf5c13bb0b79b8a5114fb3788ce414b2bf5"
SRC = ("panel236.json","blind236.json","bound236.json","blind236.py","read236.py",
       "panel236.py","bound235.json","read235.py","panel235.json","grade235.py",
       "blind235.json","grade233.py","grade230.py","correlate233.json","peel227.py")


def word(tag,j):
    return sha256(bytes.fromhex(REG)+tag.encode()+j.to_bytes(4,"big")).hexdigest()


def shuffle(tag):
    return sorted(range(3),key=lambda j:word(tag,j))


def truth(k,i):
    if k=="replay":
        return reference(i)
    if k=="balanced":
        h = word("balance",i)
        a,b = [int(h[j:j+4],16)%128+1 for j in (0,4)]
        f = 4*a*arb.pi()/arb(13).log()
        g = 4*b*arb.pi()/arb(5).log()
        return [local(15000+i*4,t)["gaps"][:2] for t in (f,g,-f-g)]
    if k=="ordinary":
        return [local(15500+j*4,arb(1+int(word("regular",j)[:4],16)%4096)/32)["gaps"][:2]
                for j in range(3*i,3*i+3)]
    refs = load("correlate233.json")["refs"]
    lifts = [refs[s][j]["gaps"][:2] for j in range(6) for s in ("primary","conjugate")]
    return [lifts[j] for j in list(combinations(range(12),3))[i]]


def indices(k,i):
    if k=="replay":
        u = order("triple"+str(i)+".b",3)
        return order("triple"+str(i)+".a",3),u,[(j+1)%3 for j in u]
    return [shuffle(k+str(i)+"."+s) for s in ("a","x","y")]


def check_measurements(k,i,packet,ref,readers,opts,pressure):
    a,x,y,bank = packet
    ids,u,v = indices(k,i)
    a0,a1 = axes(a,readers[0],pressure)
    b0,b1 = axes([l+r for l,r in zip(x,y,strict=True)],readers[1],pressure)
    for ys,idx,j in ((a0,ids,0),(a1,ids,1),(b0,u,0),(b1,v,1)):
        for (lo,hi),n in zip(ys,idx,strict=True):
            p,q = ref[n][j]
            need(lo<=p<=q<=hi,"Coordinate mismatch")
    errors = []
    for h,d in enumerate(opts):
        idx = shuffle(k+str(i)+".z"+str(h))
        peak = 0
        for m,n in zip(zlist(bank[h],d,pressure),idx,strict=True):
            xx,(r,s) = ref[n]
            lo,hi = sorted(z*d["c"] for z in xx)
            peak = max(peak,hi+s*UNIT-m,m-lo-r*UNIT)
        need(peak<=d["cap"]*UNIT,"Projection envelope")
        errors.append((peak+UNIT-1)//UNIT)
    return P.index(tuple(v.index(j) for j in u)),errors


def swap(m):
    return [0,2,1,3][m]


def score(pair,target):
    a,b = pair
    need(a["order"]==b["order"] and a["xy"]==list(map(swap,b["xy"])),"Reflection")
    need(a["xy"][target]&1,"True orientation missing")
    values = []
    for v,w in zip(a["probes"],b["probes"],strict=True):
        bits,s,d,n,gap = v
        need(w==[bits,swap(s),swap(d),n,gap],"Changed under reflection")
        need(bits>>target&1 and s&1 and d&1,"Lost solution")
        need((n==15)==(gap>0) and (n<15 or bits==1<<target),"Premature assurance")
        values.append([bits.bit_count(),int(s==1),int(d==1),int(n==15),int(not bits&1),
                       int((s&d)==1)])
    rows = {}
    for name in ("two","all"):
        bits,s,e,d,f = a[name]
        need(b[name]==[bits,*map(swap,[s,e,d,f])],"Reflection of aggregate")
        need(bits>>target&1 and s&1 and e&1 and d&1 and f&1,"Lost aggregate")
        rows[name] = [bits.bit_count(),*[int(z==1) for z in (s,e,d,f)]]
    return dict(target=target,trust=a["xy"][0],unlink=reduce_signs(a["xy"],ALL),
                first=a["order"][0],adaptive=values[0],
                fixed=[values[a["order"].index(j)] for j in range(8)],**rows)

def total(rows):
    return [sum(t==1 for t in x) for x in zip(*rows,strict=True)]


def summarize(rows,errs):
    orig = [x for x in rows if x["trust"]==2]
    a = [x["adaptive"] for x in rows]
    return dict(n=len(rows),trust=[sum(r["trust"]==j for r in rows) for j in range(4)],
                corrected=sum(r["adaptive"][1] for r in orig),
                unlinked=sum(r["unlink"]==1 for r in rows),
                first=[sum(r["first"]==j for r in rows) for j in range(8)],
                adaptive=total(a),fixed=[total([r["fixed"][i] for r in rows]) for i in range(8)],
                two=total([r["two"] for r in rows]),all=total([r["all"] for r in rows]),
                counts=Counter(str(r[0]) for r in a),peaks=list(map(max,zip(*errs,strict=True))),
                sign_only=sum(r[0]>1 and r[1] for r in a),
                direct_only=sum(r[2] and not r[1] for r in a),
                match_only=sum(r[1] and not r[2] for r in a))


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    src.update(pins("grade236.py"))
    data,b,opt = map(load,SRC[:3])
    opts = opt["options"]
    old = load("panel235.json")
    readers = load("bound235.json")["readers"]
    need(data["seed"]==REG and b["inputs"]["panel236.json"]==src["panel236.json"],"Seals")
    old_calls = load("blind235.json")["results"]
    out = {}
    for trial in ("clean","pressure"):
        summary,rows = {},{}
        for k in SETS:
            results,errs = [],[]
            for i,(obs,pair) in enumerate(zip(packets(data,old,k),b[trial][k],strict=True)):
                t,err = check_measurements(k,i,obs,truth(k,i),readers,opts,trial=="pressure")
                r = score(pair,t)
                if k=="replay":
                    orig = old_calls[trial]["fault"][i][0]["joint"]
                    need({0:3,-1:2,1:1,2:0}[orig]==r["trust"],"Old fault")
                results.append(r)
                errs.append(err)
            s = summarize(results,errs)
            summary[k] = s
            rows[k] = results
            print(trial,k,{z:v for z,v in s.items() if z not in ("peaks","fixed")},flush=True)
            print("fixed",s["fixed"])
        out[trial] = dict(summary=summary,rows=rows)
    save("grade236.json",encoded(dict(inputs=src,results=out)),write)


if __name__=="__main__":
    run(mode())
