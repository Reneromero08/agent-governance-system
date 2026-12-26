"""Grade the sealed E26 responses by integer shells and a full-template comparison.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: sealed calls, public route, quadratures, separate pure dictionary.
VERIFICATION INPUTS: withheld blends, integer shells, independent norm witnesses.
"""
from math import isqrt,gcd
import numpy as np
from scipy.linalg import qr
from flint import arb_mat as M
from base26 import pin,need,save,read,R,S,EPS,U,ctx,dot,pack,up
from source26 import recipes,grid,matrix,T
from panel import raw
ctx.prec=320
SEALED="a0da63aed87aabb3fd84bbe37f22fcc481c143922664dab874501941ab5556c5"


def norm_point(d,p,e):
    # A primitive generator of norm 2^e p. A factor and its conjugate
    # above 2 cannot both divide it. No reduced target form is consulted.
    N=(2**e)*p
    for y in range(isqrt(4*N//d)+1):
        v=4*N-d*y*y
        k=isqrt(v)
        if k*k==v and (k-y)%2==0:
            x=(k-y)//2
            if gcd(x,y)==1:
                need(x*x+x*y+(d+1)//4*y*y==N,"primitive")
                return [x,y]


def direct(d,p,mat):
    counts=[raw(*f,p) for f in grid(d)]
    need(counts[0]==0 and sum(counts)==2 and 2 in counts,"nonprincipal split")
    # The nonprincipal summand is the coefficient times half a raw shell.
    v=[-dot(row,counts[1:])/4 for row in mat]
    return v,counts.index(2)


def contains(bound,x):
    return abs(U*x-bound[0])<bound[1]


def template(t,w,J,answers,truth,recipes0):
    # Same 2(J+1) component readings. Add the pure model and its responses.
    table=[[R(line[k],1)/T for line in row] for row in t["pure"][:J+1] for k in (0,1)]
    y=[[R(row[j][k],1)/S for row in w["packets"]] for j in range(J+1) for k in (0,1)]
    a=np.array([[float(x.mid()) for x in row] for row in table])
    n=len(answers)
    ids=qr(a.T,mode="economic",pivoting=True)[2][:n].tolist()
    report=dict(scalars=2*(J+1)*n,rows=ids,certified=0)
    if len(ids)<n:
        return dict(report,reason="too few rows")
    try:
        W=M([table[i] for i in ids]).solve(M([y[i] for i in ids]),algorithm="precond")
    except (ValueError,ZeroDivisionError):
        return dict(report,reason="uncertified minor")
    if not all(x.is_finite() for row in W.tolist() for x in row):
        return dict(report,reason="nonfinite inverse")
    need(all(z in W[i,j] for j,(_,col) in enumerate(recipes0) for i,z in enumerate(col)),"weights")
    bounds=[pack(x) for x in (M([answers])*W).tolist()[0]]
    need(all(contains(b,x) for b,x in zip(bounds,truth,strict=True)),"template truth")
    report.update(certified=sum(b[1]<=EPS for b in bounds),max_radius=max(b[1] for b in bounds),
                  intervals=bounds)
    return report


def coverage(a,b):
    need(a<b,"range")
    count=int(((b-a)*U/(2*EPS)).ceil().unique_fmpz())
    return dict(ends=[pack(a),pack(b)],intervals=count)


def grade(route,design,calls,waves,tpl):
    d=route["d"]
    n=len(grid(d))-1
    mat=matrix(d,n)
    data=recipes(d,n)
    tags=[tag for tag,w in data]
    need(d==design["d"]==calls["d"]==waves["d"]==tpl["d"] and len(tags)==16,"panel")
    first,index=direct(d,2,mat)
    tower=[]
    for e,batch in enumerate(route["tickets"],1):
        need([t[0] for t in batch]==calls["transfer" if e==1 else "withheld"],"route pin")
        for p,_,_ in batch:
            point=norm_point(d,p,e)
            need(point is not None and norm_point(d,p,3-e) is None,"wrong class")
            v,loc=direct(d,p,mat)
            expected=first if e==1 else [2*x*x-1 for x in first]
            need(all(abs(a-b)<R(2)**-172 for a,b in zip(v,expected,strict=True)),"moment")
            tower.append(dict(prime=p,power=e,primitive=point,form=loc,values=[dot(v,w) for _,w in data]))
    truth=[dot(first,w) for _,w in data]
    second=tower[4]["values"]
    i,j=tags.index("middle"),tags.index("chord")
    need(abs(truth[i]-truth[j])<R(2)**-172 and abs(truth[tags.index("cancel")])<R(2)**-172,
         "exact controls")
    gap=second[j]-second[i]
    need(gap>R(1)/10,"separation")
    need(truth[tags.index("high")]-truth[tags.index("low")]>1,"phase ambiguity")
    pre=design["designs"][1]
    need(calls["calls"] and calls["calls"][0]["spec"]==pre["chosen"],"design coverage")
    scores=[]
    for arm in calls["calls"]:
        bs=arm["intervals"]
        need(all(contains(b,x) for b,x in zip(bs,truth,strict=True)),"false first answer")
        scores.append(dict(count=sum(e<=EPS for v,e in bs),
                      centers=sum(abs(v-x*U)<=EPS for (v,e),x in zip(bs,truth,strict=True)),
                      error=max(up(R(v)/U-x) for (v,e),x in zip(bs,truth,strict=True)),
                      radius=max(e for v,e in bs)))
    main=calls["calls"][0]["intervals"]
    need(scores[0]["count"]==16,"unconfirmed")
    correct=wrong=0
    for record in tower:
        v=record.pop("values")
        if record["power"]==1:
            correct+=sum(contains(b,z) for b,z in zip(main,v,strict=True))
        else:
            wrong+=sum(abs(b[0]-U*z)>EPS for b,z in zip(main,v,strict=True))
        record["truth"]=[pack(z) for z in v]
    need(correct==64 and wrong>0,"transfer")
    shuffled=sum(abs(b[0]-U*z)>EPS for b,z in zip(main,truth[1:]+truth[:1],strict=True))
    erased=sum(abs(calls["erased"][0]-U*z)>EPS for z in truth)
    need(erased and shuffled,"negative controls")
    baseline=template(tpl,waves,pre["chosen"]["J"],first,truth,data)
    # For a fixed first moment x_i, the second moment polygon is bounded
    # below by the two adjacent knots and above by the endpoints' chord.
    m=truth[i]
    def chord(a,b):
        return 2*((a+b)*m-a*b)-1
    knots=[(a,b) for a,b in zip(first,first[1:]) if a>m>b]
    need(len(knots)==1,"interior chord")
    lower=chord(*knots[0])
    upper=chord(first[0],first[-1])
    need(lower<second[i]<second[j]<upper,"feasible extremes")
    result=dict(d=d,n=n,job=tpl["counts"],tags=tags,first=[pack(x) for x in truth],shell2=index,
                knots=[pack(x) for x in first],ledger=tower,scores=scores,template=baseline,
                erased_misses=erased,shift_misses=shuffled,wrong_class_misses=wrong,
                pair=[i,j],gap=pack(gap),transfers=correct,
                phase=coverage(first[-1],first[0]),other_if_first_exact=coverage(lower,upper),
                single_missed=pre["arms"][0][0]["bound"]>EPS)
    print(d,n,scores,correct,wrong,erased,shuffled,baseline["certified"],flush=True)
    return result


def main():
    need(pin("calls.json")==SEALED,"forecast seal")
    r,d,c,w,t=map(read,("routes","design","calls","waves","templates"))
    need(c["wave"]==pin("waves.json")==t["data"] and w["unit"]==S and t["unit"]==T and
         c["reader"]==pin("reader26.py") and w["source"]==pin("source26.py") and
         w["design"]==c["design"]==pin("design.json") and d["routes"]==pin("routes.json"),"inputs")
    panels=[grade(*row) for row in zip(*(a["panels"] for a in (r,d,c,w,t)),strict=True)]
    need(len(panels)==2,"transfer")
    save("scores",dict(panels=panels,unit=U,epsilon=EPS,calls=SEALED,templates=pin("templates.json"),
                       cancellation=all(p["single_missed"] for p in panels)))


if __name__=="__main__":
    main()
