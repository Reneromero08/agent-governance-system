"""Evaluate complex phase returns independently on sealed angular and spatial fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from fractions import Fraction as F
from flint import arb,acb,ctx
from transfer252 import angle
from spatial269 import down,up,ball
from grade254 import load,check
from posterior260 import NS,lift,Z
from sample242 import seeds
from peel227 import mode,save,encoded,need

UNIT=10**13
SIGMAS=(7,10,14,20,28,40,56,80)
SPATIAL=[(a,b) for a in range(2,24) for b in range(1,a) if a*a+b*b<=23**2]


def times():
    return (arb(0),ball(F(9831,100)),4*arb.pi()/ball(F(13,5)).log(),4*arb.pi()/arb(2).log())


def basis(modes,k,sigma,t):
    d=angle((2,1),k)[1]
    return [ball(angle((a,b),k)[1]/d)*
            (acb(-arb(sigma)/2,-t/2)*(arb(a*a+b*b)/5).log()).exp() for a,b in modes]


def enclosure(z,unit=UNIT):
    return [down(z*unit),up(z*unit)]


def readings(terms,x):
    vals=[abs(sum(z*a for z,a in zip(row,x,strict=True))) for row in terms]
    need(min(vals)>0,"Nodal sample")
    return [(vals[0]/v).log() for v in vals[1:]]


def fitted():
    a,b=load("posterior260.json"),load("truth260.json")
    check(a["inputs"])
    check(b["inputs"])
    out={}
    for f,g in zip(a["rows"],b["rows"],strict=True):
        i=g["id"]
        need(i not in out and f["input"]==g["input"],"Fit identity")
        out[i]=lift(f["x"])
    need(sorted(out)==list(range(76)),"Catalogue")
    return out


def run():
    ctx.prec,ctx.threads=224,1
    archive=fitted()
    old=load("grade269.json")
    need(old["unit"]==UNIT,"Archive scale")
    panel=load("trials271.json")
    need(panel["radius"]==23 and list(NS[:2])==[10,13],"Leading terms")
    ts=times()
    freq=[[acb(0,-t/2)*(arb(m)/5).log() for m in NS] for t in ts]
    archived=[[acb(1)]+[z.exp() for z in row] for row in freq]
    weights={k:[basis(SPATIAL,k,7,t) for t in ts] for k in (8,64)}
    profiles={s:[basis(SPATIAL,8,s,ts[j]) for j in (0,2,3)] for s in SIGMAS[1:]}
    rows=[]
    gap=[]
    for i,(f,r) in enumerate(zip(panel["rows"],seeds()[4:],strict=True),4):
        need(f["seed"]==r and f["id"]==i,"Index")
        x=[ball(F(c)) for c in f["coefficients"]]
        y=[arb(1)]+[arb(t)/Z for t in archive[i]]
        need(abs(x[0]-1)<arb("1e-12") and all(abs(v)>0 for v in x[1:3]),"Spatial normalization")
        need(x[1]*y[1]<0 and x[2]*y[2]>0,"Angular and spatial signs disagree")
        obs=readings(archived,y)
        need(enclosure(obs[0])==old["controls"]["contrast"][i],"Frozen contrast")
        d={k:readings(mat,x) for k,mat in weights.items()}
        gap.append(max(up(UNIT*abs(u-v)) for u,v in zip(obs,d[64],strict=True)))
        table={str(s):[enclosure(z,10**30) for z in readings(mat,x)] for s,mat in profiles.items()}
        rows.append(dict(id=i,seed=r,mode10=enclosure(x[1]),mode13=enclosure(x[2]),
                         archive=[enclosure(v) for v in obs],
                         spatial64=[enclosure(v) for v in d[64]],
                         spatial8=[enclosure(v) for v in d[8]],profile=table))
    return dict(unit=UNIT,profile_unit=10**30,rows=rows,max_change=max(gap))


if __name__=="__main__":
    result=run()
    print(len(result["rows"]),result["max_change"])
    save("arcs271.json",encoded(result),mode())
