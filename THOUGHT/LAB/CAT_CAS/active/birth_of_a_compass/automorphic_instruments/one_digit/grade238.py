"""Validate every geometric premise before scoring the sealed probe forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from hashlib import sha256
from flint import ctx,arb

from ask238 import addressed,prefix_only
from predict238 import mask,decode,components,ticks,after,vertices,overlap
from read235 import UNIT
from grade236 import truth,shuffle
from grade233 import local
from confirm236 import marker
from bound235 import load,pins
from peel227 import lock,need,digest,save,mode,encoded
from pilot238 import prefix

FILES = ("grade238.py","bank238.json","bank238.py","pilot238.json","pilot238.py",
         "correlate233.json","grade233.py","grade230.py","grade236.py","confirm236.py",
         "bound235.json","bound236.json","panel236.json","read236.py","ask238.py",
         "expose238.py","predict238.py","peel227.py")
SEED = "fbdd3eea02ddca011bcdcab53ba9dbc898db822b1b779932f8696fdb303b3cd6"


def word(tag,i):
    return sha256(bytes.fromhex(SEED)+tag.encode()+i.to_bytes(4,"big")).hexdigest()


def identity(k,i):
    if k=="picard":
        def ids(s):
            return shuffle(k+str(i)+"."+s)
        return 1,ids,truth(k,i)
    def ids(s):
        return sorted(range(3),key=lambda n:word(k+str(i)+"."+s,n))
    s = 1-2*(int(word(k+".frame",i)[:2],16)%2)
    h = word(k+".frequency",i)
    a,b = [int(h[t:t+4],16)%128+1 for t in (0,4)]
    f = 4*a*arb.pi()/arb(13).log()
    g = 4*(128 if k=="faint" else b)*arb.pi()/arb(5).log()
    power = {"balanced":19000,"faint":19500,"transfer":20000}[k]+4*i
    ref = [local(power,u)["gaps"][:2] for u in (f,g,-f-g)]
    return s,ids,ref


def validate(identity,base,z,opts):
    s,ids,ref = identity
    a,x,y = base
    for reading,axis,order,sign in (([r[0] for r in a],0,"a",1),
                                    ([r[1] for r in a],1,"a",1),
                                    (x,0,"x",s),(y,1,"y",s)):
        for (l,h),n in zip(reading,ids(order),strict=True):
            need(all(l<=sign*v<=h for v in ref[n][axis]),"Coordinate reference")
    for j,d in enumerate(opts):
        for center,n in zip(z[j],ids("z"+str(j)),strict=True):
            for u in ref[n][0]:
                for v in ref[n][1]:
                    need(abs(center*UNIT-s*(u*d["c"]+v*UNIT))<=d["cap"]*UNIT,"New reading")
    return marker(ids("a"),ids("x"),ids("y"))


def check_shared(worlds,record,task):
    i,j,p = record
    (a,l),(b,r) = worlds[i],worlds[j]
    t = 0 if task=="sign" else 1
    need(a[t]!=b[t] and sorted(p)==[0,1,2],"Non-rival")
    for ((x,y),v),h in zip(l,p,strict=True):
        ((u,w),z) = r[h]
        need(vertices((overlap(x,u),overlap(y,w)),v+z),"No shared point")


def measure(pred,worlds,z,ds,task,pick,s,flag):
    def checked(m):
        need(m[s<0]&flag,"Lost true witness")
        return int(bool(decode(m,task)))
    need(pred["m"]==mask(k for k,r in worlds) and pred["n"]==len(worlds),"Preflight")
    if checked(pred["m"]):
        need("chosen" not in pred,"Unnecessary question")
        return {}
    if pred["shared"]:
        check_shared(worlds,pred["shared"],task)
    wins = []
    for n,j in enumerate(pred["menu"]):
        v = checked(after(worlds,ds[j],z[j]))
        need(Q(pred["scores"][n])<=0 or v,"Invalid guarantee")
        if task=="sign" and Q(pred["tails"][n][2+(s<0)])==0:
            need(not v,"A resolving reply outside support")
        wins.append(v)
    j,i,g = pred["address"]
    entry = pick(j,i)
    directed = checked(addressed(worlds,ds[j],i,z[j][entry]))
    need(Q(g)<=0 or directed,"Address guarantee")
    return dict(wins=wins,directed=directed)


def summary(calls,outcomes):
    open_cases = [(i,h,r) for i,(h,r) in enumerate(zip(calls,outcomes,strict=True)) if r]
    n = len(open_cases)
    total = len(calls)
    def count(f):
        return sum(int(f(h,r)) for _,h,r in open_cases)
    def hit(h,r,key):
        return r["wins"][h["menu"].index(h[key])]
    if not open_cases:
        return dict(total=total,ask=0)
    menu = open_cases[0][1]["menu"]
    rows = [h["menu"]==menu for _,h,_ in open_cases]
    choices = ("chosen","box","clean","reply") if "tails" in open_cases[0][1] else ("chosen","box")
    record = dict(total=total,ask=n,first=total-n,
                  by_slot=[count(lambda h,r:r["wins"][j]) for j in range(6)],
                  any=count(lambda h,r:any(r["wins"])),
                  policy={k:count(lambda h,r:hit(h,r,k)) for k in choices},
                  guaranteed=count(lambda h,r:max(map(Q,h["scores"]))>0),
                  box_guaranteed=count(lambda h,r:max(map(Q,h["boxes"]))>0),
                  different=count(lambda h,r:h["chosen"]!=h["box"]),
                  shared=count(lambda h,r:h["shared"] is not None),
                  shared_hit=count(lambda h,r:h["shared"] and hit(h,r,"chosen") or False),
                  address=count(lambda h,r:r["directed"]),
                  address_guaranteed=count(lambda h,r:Q(h["address"][2])>0),
                  address_shared=count(lambda h,r:h["shared"] and r["directed"] or False),
                  misses=[i for i,h,r in open_cases if not hit(h,r,"chosen") and any(r["wins"])])
    if all(rows):
        record["menu"] = menu
    if "tails" in open_cases[0][1]:
        zero = [(i,j,r["wins"][t],max(map(Q,f[2:]))==0) for i,h,r in open_cases
                for t,(j,f) in enumerate(zip(h["menu"],h["tails"],strict=True)) if max(map(Q,f[:2]))==0]
        record.update(both_clean_zero=len(zero),equal=sum(eq for i,j,w,eq in zero),
                      zero_hits=[[i,j] for i,j,w,eq in zero if w])
    return record


def score(k,rows,bank,calls,ds,readers):
    task = "link" if k=="picard" else "sign"
    idx = prefix(k)
    menu = [j for j in range(8) if j not in idx]
    ref = [identity(k,i) for i in range(len(rows))]
    totals,answers = {},{}
    for name,plans in calls.items():
        outcomes = []
        stress = name=="stress"
        for i,(row,columns,pred) in enumerate(zip(rows,bank,plans,strict=True)):
            base,paid = prefix_only(row,readers,ds,idx,stress,False)
            z = dict(paid)
            z.update({j:ticks(v,ds[j],stress) for j,v in zip(menu,columns,strict=True)})
            flag = validate(ref[i],base,z,ds)
            s,ids,_ = ref[i]
            worlds = list(components(base,paid,ds))
            need(pred["prefix"]==list(idx) and pred.get("menu",menu)==menu,"Menu")
            def pick(j,r):
                return ids("z"+str(j)).index(ids("y")[r])
            outcomes.append(measure(pred,worlds,z,ds,task,pick,s,flag))
        totals[name] = summary(plans,outcomes)
        answers[name] = outcomes
        print(k,name,totals[name],flush=True)
    return totals,answers


def run(write):
    ctx.threads,ctx.prec = 1,192
    a,b = load("pilot238.json"),load("bank238.json")
    need(digest(lock("pilot238.json"))==b["inputs"]["pilot238.json"] and
         a["seed"]==digest(lock("register238.json"))==SEED,"Seal")
    for o in (a,b):
        need(o["inputs"]==pins(*o["inputs"]),"Changed input")
    readers,ds = load("bound235.json")["readers"],load("bound236.json")["options"]
    totals,answers = {},{}
    for k,rows in a["rows"].items():
        totals[k],answers[k] = score(k,rows,b["bank"][k],a["calls"][k],ds,readers)
    left,right = [totals[k]["nominal"] for k in ("balanced","faint")]
    fixed = [x+y for x,y in zip(left["by_slot"],right["by_slot"],strict=True)]
    primary = dict(menu=left["menu"],fixed=fixed,uniform=str(Q(sum(fixed),6)),
                   chosen=left["policy"]["chosen"]+right["policy"]["chosen"],
                   available=left["any"]+right["any"],ask=left["ask"]+right["ask"],
                   guaranteed=left["guaranteed"]+right["guaranteed"])
    print("Primary",primary,flush=True)
    save("grade238.json",encoded(dict(inputs=pins(*FILES),totals=totals,
                                      primary=primary,outcomes=answers)),write)


if __name__=="__main__":
    run(mode())
