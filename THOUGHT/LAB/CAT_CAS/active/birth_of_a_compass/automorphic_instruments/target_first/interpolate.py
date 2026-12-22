"""Retrospective exact interpolation and the predeclared fixed opening control.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
from predict import (prediction,read,save,need,arb,acb,arb_mat,free,at,form,rx,apply,coeff,sys)
import oracle
from check import lines,evaluate
from collections import Counter


def interpolation(key,a,b,history):
    # a = untwisted interpolant, b = actual twisted source
    k,d,i,q,s=a
    need(a[:3]==b[:3] and q==1 and b[3]==4 and s==-b[-1],"common law")
    need(key[3]==4 and lines(k)[i]==key[1] and key[-1]==b[-1],"true rival")
    true=oracle.weights(key)
    matrix=[]
    rhs=[]
    samples=[]
    for p,j in history:
        need(p%4==1 and d%p,"different prime class")
        t=at(p,j)
        base=rx(tuple(a),p,j)
        need(abs(base)>0,"zero")
        y=evaluate(b,true,p,j)
        offset,tags=form(tuple(a),p,j)
        projected=(y-offset)/base
        need(projected.imag.contains(0),"phase")
        if p!=17 and j==0:
            continue
        matrix.append([(v/base).real for v in tags])
        rhs.append([projected.real])
        samples.append([p,j])
    n=len(free(d,s))
    need(n==len(matrix),"square")
    mat=arb_mat(matrix)
    need(abs(mat.det())>0,"rank")
    x=mat.solve(arb_mat(rhs)).entries()
    def gap(p,j):
        return abs(apply(form(tuple(a),p,j),x)-evaluate(b,true,p,j))
    for p,j in history:
        need(gap(p,j)<arb("1e-28"),"exact interpolation enclosure")
    target=gap(0,0)
    spatial=gap(0,1)
    nxt=gap(7,0)
    common=evaluate(b,true,17,0)
    u=acb(7)**acb(arb("-0.5"),-at(7,0))
    v=acb(17)**acb(arb("-0.5"),-at(17,0))
    predicted=abs(2*coeff(k,i,7)*u*common/(1-coeff(k,i,17)*v+v*v))
    need(nxt.overlaps(predicted) and nxt>2*arb("1e-18"),"ratio")
    need(target>arb("2e-7") or spatial>arb("2e-7"),"distinct observable")
    def lower(t):
        return float(t.lower())*0.999999
    return dict(model=a,n=n,full_gap=lower(target),spatial_gap=lower(spatial),
                prime7_gap=lower(nxt),det=lower(abs(mat.det())),max_abs_weight=max(float(abs(z).upper()) for z in x))


def score():
    fixed=read("fixed")
    tapes=read("gas")
    keys=read("keys")
    group=Counter()
    for j,(row,v,key) in enumerate(zip(tapes,fixed["laws"],keys,strict=True)):
        data=[[p,h,x] for p,z in row[:2]+[[3,fixed["raw"][j]]] for h,x in enumerate(z)]
        z=prediction((v["law"],data,0))
        k,line,d,q,s=key
        need((k,d,lines(k).index(line),q,s) in z.get("models",[]),"control exclusion")
        if "answer" in z:
            for t,box in enumerate(z["answer"]):
                val=evaluate((k,d,lines(k).index(line),q,s),oracle.weights(key),0,t)
                need(all((arb(lo).union(arb(hi))/10**14).contains(u)
                         for (lo,hi),u in zip(box,[val.real,val.imag])),"fixed target")
        group["answer" if "answer" in z else "challenge" if "ask" in z else "unresolved"]+=1
    details=[]
    for idx,r,a,b,(p,h),*_ in read("grade")["challenges"]:
        if a==b:
            continue
        need([p,h]==[7,0],"query")
        history=[(q,j) for q,_ in tapes[idx] for j in range(3)]
        for j in range(r):
            history.append(read("round"+str(j))[idx]["ask"])
        details.append(interpolation(keys[idx],a,b,history))
    need(len(details)==20,"coverage")
    print(group,len(details))
    for t in ("full_gap","spatial_gap","prime7_gap","max_abs_weight"):
        print(t,min(x[t] for x in details),max(x[t] for x in details))
    return dict(fixed=dict(group),details=details)


if __name__=="__main__":
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    save("interpolation",score(),check)
