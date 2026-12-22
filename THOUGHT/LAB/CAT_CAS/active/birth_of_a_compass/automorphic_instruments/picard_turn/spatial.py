"""Integrate the reflected spatial signal. No Euler data or gamma quotients.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from integrate import *
guard(["../picard_mellin/wave","../picard_pair/even"],"left")
W=chart("../picard_mellin/wave","modes")
D=chart("../picard_pair/even")
d=(2-W[11,2]-3*(W[4,3]/2)**2).sqrt()
need(d>0 and W[2,1]==1 and len(W)==171 and len(D)==208,"chart")
def odd(x,y):
    t=x*y*(abs(x)-abs(y))
    if not t:
        return R(0)
    return (1 if t>0 else -1)*W[max(abs(x),abs(y)),min(abs(x),abs(y))]
def down(x,y):
    return R(0) if x%5 or y%5 else odd(x//5,y//5)
groups={h:{} for h in hs}
projected=0
for (x,y),c in D.items():
    q=x*x+y*y
    need(0<=y<=x and 1<=q<=484,"index")
    if 5*q<=484:
        v=(odd(2*x-y,x+2*y)-odd(2*x+y,2*y-x)+down(2*x+y,2*y-x)-down(2*x-y,x+2*y))/2
        need(v.overlaps(c),"transport")
        c=v
        projected+=1
    n=1 if y in (0,x) else 2
    for h in hs:
        z=C(x,y)**h
        row=groups[h]
        row[q]=row.get(q,C(0))+n*C(c*z.real,d*odd(x,y)*z.imag)
need(projected==44 and all(g[1]==1 for g in groups.values()),"projection")
radii={q:2*pi*R(q).sqrt() for q in groups[4]}
K=kernel()
acc={h:[C(0) for t in freq] for h in hs}
strip={}
for j in range(-8,end+1):
    y=(R(j)/step).exp()
    vals={q:K(a*y) for q,a in radii.items()}
    phases=turns(j)
    for h in hs:
        F=inflate(y**(h+1)*sum(v*vals[q] for q,v in groups[h].items()),shell(y,h))
        if j<=0:
            strip[h,-j]=F
        if 0<=j<=8:
            need(F.overlaps(strip[h,j].conjugate()),"inversion")
        high=F*y**(1-offset)/step
        low=F.conjugate()*y**(offset-1)/step if j>8 else C(0)
        for i,p in enumerate(phases):
            acc[h][i]+=high*p.conjugate()+low*p
q=quad()
out={str(h):[encode(inflate(z,q)) for z in acc[h]] for h in hs}
save("left",dict(integrals=out,projected=projected,normalization=d.str(18),radii=len(radii)))
print("spatial",projected,len(radii),out["4"][4],out["8"][4])
