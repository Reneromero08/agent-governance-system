"""Unblind only after calls. Include all false sign and scale aliases.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from classes import *
from collections import Counter
def product_check(d,l,target):
    v=acb(1)
    for p in range(2,1001):
        if prime(p):
            a,c=local(d,l,p)
            w=(-acb(6,3)*arb(p).log()).exp()
            v/=1-a*w+c*w*w
    err=abs(v)*((arb(4)/(5*1000**5)).exp()-1)
    diff=abs(v-acb(*target)/10**16)
    need(diff<err+arb("2e-16") and err<arb("1e-14"),"product")
    return [ceil(x*10**20) for x in [diff,err]]
def run():
    A=get("forecast")
    B=get("validation")
    need(len(A)==len(B)==6,"wave count")
    need(A.keys()==B.keys(),"coverage")
    key=get("key")
    need(key==get("choice"),"wrong label")
    bins=Counter()
    margin=[]
    widths=[]
    separation=[]
    tests=[]
    products={}
    rows=[]
    for (d,l,p),fits,request,row,again in zip(key,get("fits"),get("requests"),
                  get("phases"),get("answers"),strict=True):
        for j,q in enumerate(row,1):
            f,z=roots(d,p,1,arb(j)/4)
            a,c=model(d,l,p)
            need(dec(q).overlaps(f*project(1+a*z+c*z*z)),"phase check")
        hits=[]
        for v,sign,q,range_ in fits:
            need(range_!="unresolved","singular")
            widths.extend(y-x for x,y in range_)
            if v==d:
                need(sign==1 and (q==p or p==1),"unexpected alias")
                hits.append(q)
                need(all(lo<=x*10**21<=hi for (lo,hi),x in zip(range_,model(d,l,p))),"outside")
            else:
                need(d==23 and p in (1,23) and q==23 and v==1,"alias")
                b,_=model(d,l,p)
                need(all(lo<=x*10**21<=hi for (lo,hi),x in zip(range_,[b+sign,b*sign])),"endpoint")
        if p==1:
            need(hits==primes,"intact")
            bins["intact"]+=1
        else:
            need(hits==[p],"missing")
            bins["erased_unique" if len(fits)==1 else "erased_ambiguous"]+=1
        bins["sign_ambiguous"]+=len(set(f[1] for f in fits))>1
        idx=index(d,p) if p!=1 else -3
        kind="split" if idx>0 else {-3:"intact",-2:"ramified",-1:"inert",0:"principal"}[idx]
        opt=locate(fits)
        need(len(opt)==(1 if idx>0 else size(d)//2),"phase orbit")
        need(bool(request)==(len(opt)>1),"question count")
        if request:
            vals=[phase(d,i,request) for _,i,_ in opt]
            floor=min(int((abs(x-y)*10**12).lower().floor().unique_fmpz()) for x,y in combinations(vals,2))
            margin.append(floor)
            need(sum(dec(again).overlaps(x) for x in vals)==1,"answer")
        rows.append([d,l,p,kind,len(fits),len(opt),request])
        tag=str([d,l])
        if tag in products:
            continue
        products[tag]=product_check(d,l,B[tag][1])
        for i in range(1,size(d)//2+1):
            for a,b in zip(A[str([d,i])],B[tag],strict=True):
                diff=abs(acb(*a)-acb(*b))
                if i==l:
                    need(diff+5<10**4,"forecast")
                    tests.append(ceil(diff))
                else:
                    need(diff-5>10**4,"wrong branch")
                    separation.append(int((diff-5).lower().floor().unique_fmpz()))
    need(max(widths)<10**13,"fit width")
    return dict(counts=dict(bins),width_e21=max(widths),additional=len(margin),
                minimum_question_gap_e12=min(margin),correct_e16=tests,
                rejected=len(separation),minimum_wrong_e16=min(separation),products_e20=products,
                rows=sorted(rows))
if __name__=="__main__":
    a=run()
    record("audit",a)
    print({k:v for k,v in a.items() if k!="rows"})
    print(Counter((r[0],r[3],r[6]) for r in a["rows"]))
