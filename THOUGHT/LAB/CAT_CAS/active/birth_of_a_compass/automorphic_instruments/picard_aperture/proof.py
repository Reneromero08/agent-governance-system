"""Rational certificate including arbitrary positive mixtures on the seven windows.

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
from fractions import Fraction as F
Z=10**24
E=F(46,10**11)
radius=F(1,10**10)
def check():
    pure={(i,h):(F(l),F(u)) for i,h,l,u in get("../theta_overlap/radial")["bounds"][:35]}
    tm={(i,h):(a,b,c) for i,h,a,b,c in get("templates")}
    def R(x):
        return F(x,Z)
    def cut(a,x):
        return R(a[0])<=x<=R(a[1])
    fee=((1+F(4,10**12))/(1-F(4,10**12)))**2-1
    need(fee*F(11,10)<F(2,10**11),"perturbation")
    detail=[]
    challenges=[]
    for h in hs:
        k=82+h
        d=4*(k+1)
        e=d+8
        x=[k*k+F(z)**2 for z in centers()]
        dx=F(14,10**9)
        need(all(2*F(z)*radius+radius**2<dx for z in centers()),"windows")
        L=x[0]-dx
        U=x[6]+dx
        W=U-L
        need(W<67 and W<L and W<e,"support")
        alpha=(e+8*L/d-W)/(U**3*(1+(d+W)/L)**2)
        cap=E*(1+F(e,d))/alpha
        shift=cap/d+E*U**2/d
        need(1+(d+W)/L<F(11,10),"K0")
        need((U+d)*(U+d+e)/(L+d)**2<F(11,10),"K1")
        for b,p in enumerate(x):
            u,v,w=tm[b,h]
            K=1+d/p
            T=1+e/(p+d)
            for interval,z in [(u,K),(v,T)]:
                need(max(abs(R(a)-z) for a in interval)+F(2,10**11)<E,"tube")
                need(cut(interval,z-F(3,10**11)) and cut(interval,z+F(3,10**11)),"pure")
            need(pure[b,h][0]<K<pure[b,h][1],"unit ablation")
            for (j,h2),(l,u2) in pure.items():
                if h!=h2:
                    need(1+d/L+W*W/L**2+F(2,10**11)<l or
                         1+d/U-F(2,10**11)>u2,"cross harmonic")
            if b in [0,6]:
                need(min(x[1]-x[0],x[6]-x[5])>shift+dx,"end")
                continue
            left=x[b-1]+dx
            right=x[b+1]-dx
            lower=min((m-left)*(right-m) for m in [p-shift,p+shift])
            need(left<p-shift and right>p+shift and lower>cap,"excluded hull")
            detail.append([h,b,ceilfrac(cap*1000),int(lower*1000),ceilfrac(shift*1000)])
        for i,b,j in combinations(range(7),3):
            def q(t):
                m=t*x[i]+(1-t)*x[j]
                return d/m+t*(1-t)*(x[j]-x[i])**2/m**2
            need(d/x[i]-d/x[b]>E and d/x[b]-d/x[j]>E,"IVT")
            # Replace r by its center. Each X moves by at most dx.
            extra=(d*dx+4*W*dx)/L**2+2*W**2*dx/L**3
            a,z=F(0),F(1)
            for _ in range(64):
                t=(a+z)/2
                if q(t)<d/x[b]:
                    a=t
                else:
                    z=t
            # q'(t)>=gap*(d-gap)/U^2 on the entire interval.
            gap=x[j]-x[i]
            wiggle=(E+extra)*U**2/(gap*(d-gap))+F(1,10**10)
            a,z=a-wiggle,z+wiggle
            need(0<a<z<1,"shares")
            c=tm[b,h][2]
            def mix(t,r):
                return t*R(tm[i,h][2][r])+(1-t)*R(tm[j,h][2][r])
            margin=max(min(mix(t,0) for t in (a,z))-R(c[1]),
                       R(c[0])-max(mix(t,1) for t in (a,z)))
            challenges.append([[i,b,j,h],int(a*10**12),ceilfrac(z*10**12),int(margin*10**12)])
    return dict(cap_lower_shift_milli=detail,share_margin_trillionths=challenges)
def ceilfrac(x):
    return -int((-x).__floor__())
if __name__=="__main__":
    a=check()
    print(min(a["share_margin_trillionths"],key=lambda v:v[3]))
    print(min(a["cap_lower_shift_milli"],key=lambda v:v[3]-v[2]))
    record("proof",a)
