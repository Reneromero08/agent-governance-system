"""Score the locked decisions and test a three-component counterexample.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
"""
from base import *
Z=10**24
def run():
    p=get("proof")
    shares={tuple(u):(a,b,c) for u,a,b,c in p["share_margin_trillionths"]}
    tm={(i,h):(x,y,z) for i,h,x,y,z in get("templates")}
    calls=get("calls")
    pure={}
    stats=[]
    for ((i,b,j,h),t),first,extra,guess,ok in zip(
            get("key"),get("first"),get("returns"),calls,get("decisions"),strict=True):
        need([b,h]==guess,"assignment")
        u,v,w=tm[b,h]
        need(u[0]<=first<=u[1],"prefix")
        x,y=extra
        if t is None:
            need(i==b==j and all(ok),"false positive")
            pure[b,h]=first
        else:
            a,z,margin=shares[i,b,j,h]
            need(i<b<j and a*10**12<t<z*10**12,"mix")
            need(margin>0 and x<v[0] and not any(ok),"challenge")
            stats.append([i,b,j,h,first,(v[0]-x),max(w[0]-y,y-w[1]),t,margin])
    need(len(pure)==35 and len(stats)==len(shares)==175,"coverage")
    need(set(tuple(r[:4]) for r in stats)==set(shares),"cohort")
    need(all(pure[b,h]==first for i,b,j,h,first,*_ in stats),"collision")
    # Check opposite diagonal signs at the two curvature matches.
    for h in hs:
        a=tm[3,h][2]
        i=tm[0,h][2]
        for j in [4,6]:
            d=tm[j,h][2]
            u,v,_=shares[0,3,j,h]
            L=min(t*i[0]+(10**12-t)*d[0] for t in (u,v))
            U=max(t*i[1]+(10**12-t)*d[1] for t in (u,v))
            need(U<a[0]*10**12 if j==4 else L>a[1]*10**12,"opposite sides")
    return dict(pure=len(pure),impostors=len(stats),all_accepted_prefix=True,
                fourth_rejected=sum(r[5]>0 for r in stats),diagonal_rejected=sum(r[6]>0 for r in stats),
                analytic_min_margin_trillionths=min(r[8] for r in stats),
                table=sorted(stats))
if __name__=="__main__":
    a=run()
    print({k:v for k,v in a.items() if k!="table"})
    record("audit",a)
