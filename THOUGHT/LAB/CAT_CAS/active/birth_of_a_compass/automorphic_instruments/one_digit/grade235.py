"""Grade sealed measurements against independent character weights and Picard intervals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import comb
from flint import arb,ctx

from grade233 import local,grade_sign
from grade234 import rho
from bound235 import load,pins
from read235 import UNIT,first,extend,SHELL,CUTS
from peel227 import HERE,digest,lock,need,mode,save,encoded

SEED = "86ebbe662c138778538973330c52875bf43d69ec"
SRC = ("bound235.json","panel235.json","blind235.json","JOINT_PLAN235.md","panel235.py","blind235.py",
       "read235.py","correlate233.json","grade234.py","grade233.py","grade230.py","instrument233.json",
       "bound235.py","peel227.py")


def hashword(tag,j):
    return sha256(bytes.fromhex(SEED)+tag.encode()+j.to_bytes(4,"big")).hexdigest()


def order(tag,n):
    return sorted(range(n),key=lambda j:hashword(tag,j))


def reference(j):
    a,b = [1+int(hashword("coeff",j)[k:k+4],16)%128 for k in (0,4)]
    f = 4*a*arb.pi()/arb(13).log()
    g = 4*b*arb.pi()/arb(5).log()
    rows = [local(9000+4*j,t)["gaps"][:2] for t in (f,g,-f-g)]
    for i in (0,1):
        lo,hi = rows[1-i][i]
        x,y = rows[i][i]
        u,v = rows[2][i]
        need(lo<=0<=hi and x*y>0 and x+u<=0<=y+v,"Balanced triple")
    return rows


def gaps(tag,power,j):
    freq = arb(1+int(hashword(tag,j)[:4],16)%4096)/32
    return local(power+4*j,freq)["gaps"]


def orientation(calls):
    a,b = calls
    if 2 in calls:
        return "invalid"
    if a==-1 or b==1:
        return "wrong"
    return "both" if a==1 and b==-1 else "partial" if a or b else "neither"


def classify(groups,refs=None):
    counts,prices,dist,forced = {},Counter(),{},Counter()
    for i,pair in enumerate(groups):
        for name,field in (("weak",lambda a:a["weak"][0]),("loud",lambda a:a["loud"][0]),
                           ("joint",lambda a:a["joint"]),("x",lambda a:a["axes"][0]),
                           ("y",lambda a:a["axes"][1]),("discontinuous",lambda a:a["first"]),
                           ("rank",lambda a:a["coin"]["full"])):
            score = orientation([field(a) for a in pair])
            counts.setdefault(name,Counter())[score] += 1
        for j,cap in enumerate((556,288,220)):
            score = orientation([a["bit"][j] for a in pair])
            tag = "bit"+str(j+1)
            counts.setdefault(tag,Counter())[score] += 1
            if refs is not None:
                x,y = [min(map(abs,refs[i][l][l])) for l in (0,1)]
                if x>877*10**8 and y>cap*10**9:
                    forced[tag] += 1
                    need(score=="both","False guarantee")
        for name in ("weak","loud"):
            need(all(v[name][0]==v["joint"] for v in pair),"Inconsistent final answer")
            k = pair[0][name][1]
            need(k==pair[1][name][1],"Frame cost")
            prices[name] += k
            dist.setdefault(name,Counter())[str(k)] += 1
    return dict(counts=counts,extra=prices,hist=dist,forced=forced)


def measurements(g,truth,readers,tag,stress):
    peak = []
    for k,(letter,r) in enumerate(zip(("a","b"),readers,strict=True)):
        errs = [0]*4
        for i,row in zip(order(tag+"."+letter,len(truth)),g[k],strict=True):
            x,c = first(row,r,stress)
            (a,b),(u,v) = truth[i][:2]
            errs[0] = max(errs[0],b-x,x-a)
            need(errs[0]<=c,"x")
            for j in (1,2,3):
                lo,hi = extend(row,r,stress,j,SHELL)
                need(lo<=u<=v<=hi,"Outside interval")
                y = (lo+hi)//2
                errs[j] = max(errs[j],v-y,y-u)
        peak.append(errs)
    return peak


def picard(tab,r,truth,readers,stress):
    ids = [order("picard."+letter,12) for letter in ("a","b")]
    error = measurements(tab,truth,readers,"picard",stress)
    # The bin membership argument charges the complete ten ppm envelope.
    limits = [0]+[i*10**6 for i in CUTS]+[4*UNIT]
    margins = []
    for i in range(6):
        a,b = truth[2*i][0]
        j, = [k for k in range(6) if limits[k]<a<=b<limits[k+1]]
        margins.append([j,min(a-limits[j],limits[j+1]-b)])
    need(len({j for j,c in margins})==6,"Bins")
    def index(mask,perm):
        return sum(((mask>>i)&1)<<j for j,i in enumerate(perm))-1
    counts = Counter()
    for mask in range(1,4096):
        closed = all(((mask>>j)&3) in (0,3) for j in range(0,12,2))
        a,b = [index(mask,p) for p in ids]
        bit = r[0]["by_mask"][0][a]
        calls = [0 if t[b]=="0" else 1 if t[b]==bit else -1 for t in r[1]["by_mask"]]
        need((bit=="0")==closed and (calls==([0,0] if closed else [1,-1])),"Mask")
        counts["closed" if closed else "both"] += 1
    return dict(counts=counts,bins=margins,peak=error)


def public(rows,groups,readers,stress,ref):
    rates = {d:[] for d in (1,3,7,15)}
    c = Counter()
    peak = [0,0]
    for j,(frame,group) in enumerate(zip(rows,groups,strict=True)):
        c["total"] += 1
        u = ref[48*j:48*(j+1)]
        lo,hi = rho(u)
        c["promise"] += int(lo>=8*10**10)
        need(lo>=8*10**10 or hi<8*10**10,"Threshold")
        for k,letter in enumerate(("a","b")):
            for i,r in zip(order("sample"+str(j)+"."+letter,48),group[k],strict=True):
                x,t = first(r,readers[k],stress)
                peak[k] = max(peak[k],x-u[i][0],u[i][1]-x)
                need(peak[k]<=t,"Character envelope")
        a,b = (r["coin"] for r in frame)
        need(a["counts"]==b["counts"] and a["active"]==b["active"],"Reflection")
        for key in ("full","reply"):
            result = orientation([a[key],b[key]])
            need(result in ("both","neither"),"Orientation")
            c[key] += int(result=="both")
        c["first_wrong"] += int(orientation([v["first"] for v in frame])=="wrong")
        for d,k,n in a["counts"]:
            if lo>=8*10**10:
                need(k*24>=d*n,"Random guarantee")
            rates[d].append([k,n])
    values = {}
    for d,table in rates.items():
        nums,n = [k for k,m in table],comb(24,d)
        need(all(v==n for k,v in table),"Base")
        values[str(d)] = dict(total=sum(nums),possible=n*len(rows),worst=min(nums),base=n,
                              perfect=nums.count(n))
    return dict(counts=c,rates=values,peak=peak)


def transfer(signs):
    truth = [gaps("transfer",14400,j)[2:] for j in range(48)]
    out = []
    for k in (0,1):
        c = {u:Counter() for u in ("clean","robust","stale")}
        for i,j in enumerate(order("other",48)):
            raw,rev = [p[i][k] for p in signs]
            need(raw==[-x for x in rev],"Frame")
            for u,x in zip(c,(-rev[1],-rev[2],rev[1]),strict=True):
                c[u][grade_sign(x,*truth[j][k])] += 1
        out.append(c)
    return dict(refs=truth,counts=out)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {p:digest(lock(p)) for p in SRC}
    src.update(pins("grade235.py"))
    b,p,f = map(load,SRC[:3])
    need(p["seed"]==SEED and f["inputs"]["panel235.json"]==src["panel235.json"],"Seal")
    refs = [reference(j) for j in range(96)]
    saved = load("correlate233.json")["refs"]
    wave = [saved[k][i]["gaps"] for i in range(6) for k in ("primary","conjugate")]
    other = [gaps("new",9600,j)[0] for j in range(24*48)]
    out = {}
    for trial,x in f["results"].items():
        stress = trial=="pressure"
        peaks = [measurements(g,r,b["readers"],"triple"+str(j),stress)
                 for j,(g,r) in enumerate(zip(p["triple"],refs,strict=True))]
        result = dict(triple=classify(x["triple"],refs),twins=classify(x["twins"]),
                      fault=classify(x["fault"]),retry=classify([x["retry"]]),
                      public=public(x["sample"],p["sample"],b["readers"],stress,other),
                      wave=picard(p["picard"],x["picard"],wave,b["readers"],stress),
                      peak=[[max(v[i][k] for v in peaks) for k in range(4)] for i in (0,1)])
        print(trial)
        for name in ("triple","twins","fault","retry"):
            z = result[name]
            print(name,dict(z["counts"]["joint"]),dict(z["extra"]),dict(z["forced"]))
        print(result["public"],result["wave"])
        out[trial] = result
    trans = transfer(f["transfer"])
    print(trans["counts"])
    save("grade235.json",encoded(dict(inputs=src,unit=UNIT,references=refs,sample=other,
         wave=wave,results=out,transfer=trans)),write)


if __name__=="__main__":
    run(mode())
