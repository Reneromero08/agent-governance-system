"""Verify the two sides with integer arithmetic, no floating point linear algebra.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from math import isqrt,comb
from itertools import combinations
from common import read,pin,check,save,S,T,U,O,H,E


def classes(p):
    return [[i for i,(d,j) in enumerate(p["columns"]) if d==group] for group in p["groups"]]


def upper(tag,p,rule):
    rows=p["rows"]
    groups=classes(p)
    m=len(rows)
    r=len(p["columns"])
    k=r//2
    check(len(groups)==3 and m==k+2 and len(rule["caps"])==m,"dimensions")
    gas=tag!="walk"
    # Bound the height-dependent price by a sum of squares for each character.
    for row,cap in zip(rows,rule["caps"]):
        check(1<=cap<=25 and len(row)==r,"sensor cap")
        for g in groups:
            if gas and cap!=25:
                value=sum((abs(q)+1)**2 for i in g for q in row[i])
                check((2*len(g)-1)*value<=(S*cap)**2,"price")
    costs={}
    for name,entry in dict(chosen=rule["plan"],**rule["controls"]).items():
        sites=entry["sites"]
        check(len(set(sites))==len(sites)==(m if name=="full" else k),"site count")
        check(all(0<=j<m for j in sites) and len(entry["forms"])==3,"sites")
        check(len(entry["limits_e15"])==3,"limits")
        for g,form,limit in zip(groups,entry["forms"],entry["limits_e15"]):
            check(len(form)==1+2*len(sites),"form size")
            dots=[(form[0]-T*int(i in g))*S for i in range(r)]
            price=S*T//O
            coeff=0
            for j,x,y in zip(sites,form[1::2],form[2::2]):
                for i,(u,v) in enumerate(rows[j]):
                    dots[i]+=u*x+v*y
                amp=1+isqrt(x*x+y*y)
                check(amp**2>=x*x+y*y,"gain bound")
                price+=amp*(rule["caps"][j]*(S//E)+S//U)
                coeff+=abs(x)+abs(y)
            price+=coeff*(2*max(map(len,groups)) if gas else 1)
            price+=max(2*sum(abs(dots[i]) for i in b) for b in groups) if gas else max(map(abs,dots))
            check((limit-1)*S*T < price*10**15 <= limit*S*T,"dual budget")
        costs[name]=max(entry["limits_e15"])
    check(costs["chosen"]==min(rule["all_costs_e15"]),"selection")
    return costs


def lower(p,rule,record):
    # Directly test both physical mixtures at every queried coordinate.
    fields=classes(p)
    r=len(p["columns"])
    k=r//2
    denom=r*H
    m=len(p["rows"])
    paid=rule["plan"]["sites"]
    center=record["centroid"]
    cols=[[pair[q] for pair in row] for row in p["rows"] for q in (0,1)]
    check(len(center)==2*m,"common history")
    for b,c in zip(cols,center):
        check(2*abs(S*r*c-U*sum(b))<=S*r,"centroid")
    def prove(w,axes):
        z=w["z"]
        check(len(z)==r and all(isinstance(x,int) for x in z),"integer axis")
        diff=max(2*abs(sum(z[i] for i in g)) for g in fields)
        check(diff*4096>=denom and w["wide"] and w["gap_floor_ppb"]==diff*10**9//denom,"target gap")
        errors=[]
        for sign in (-1,1):
            prob=[H+sign*t for t in z]
            check(sum(prob)==denom and min(prob)>=0,"positive rival")
            for axis in axes:
                num=sum(u*v for u,v in zip(prob,cols[axis]))
                errors.append(abs(num-center[axis]*(S//U)*denom)+denom)
        # Two rectangular deviations imply one disk of radius 1/E.
        err=max(errors)
        check(2*(E*err)**2<(S*denom)**2 and w["inside"],"transcript")
        return diff,err
    seen=set()
    best=None
    scale=S*denom
    for w in record["paths"]:
        omit=tuple(w["drop"])
        check(omit not in seen,"duplicate path")
        seen.add(omit)
        axes=[j for j in range(2*m) if j//2 not in omit]
        diff,err=prove(w,axes)
        gaps=[]
        for j in paid:
            if j in omit:
                # One separating real or imaginary coordinate suffices.
                for axis in (2*j,2*j+1):
                    gap=2*abs(sum(x*y for x,y in zip(w["z"],cols[axis])))-2*denom
                    ratio=(gap*E*U)//(2*scale*(rule["caps"][j]*U+E))
                    gaps.append((ratio,axis))
        ratio,axis=max(gaps)
        check(ratio>1,"added site")
        values=dict(dropped=list(omit),gap_ppb=w["gap_floor_ppb"],
                    coordinate_noise_ppb=-(-err*E*10**9//scale),separating_site=axis//2,
                    coordinate=axis%2,disjoint_ratio_floor=ratio)
        if best is None or diff<best[0]:
            best=diff,values,w["z"]
    check(seen==set(combinations(range(m),3)) and len(seen)==comb(m,k-1),"all paths")
    diff,_=prove(record["real"],range(0,2*m,2))
    masses=[[sum(H+sign*best[2][i] for i in g) for g in fields] for sign in (-1,1)]
    return dict(count=len(seen),smallest=best[1],mass_numerators=masses,denominator=denom,
                real_only_gap_ppb=diff*10**9//denom)


if __name__=="__main__":
    bank=read("bank16")
    rules,alt=read("filters"),read("rivals")
    check(rules["bank"]==alt["bank"]==pin("bank16")==read("independent")["bank"]
          and rules["rivals"]==pin("rivals"),"dependency drift")
    verified={}
    for tag,p in bank.items():
        rule=rules["panels"][tag]
        a=upper(tag,p,rule)
        b=lower(p,rule,alt["panels"][tag])
        check(a["chosen"]*8192<10**15,"upper incomplete")
        verified[tag]=dict(upper_e15=a,lower=b)
        print(tag,a,b["count"],b["smallest"])
    save("audit",verified)
