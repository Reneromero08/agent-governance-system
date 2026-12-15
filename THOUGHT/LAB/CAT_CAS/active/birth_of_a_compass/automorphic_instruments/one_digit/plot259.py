"""Plot finite depth prices and a slice of the normalized complex wave plane.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import sin
from io import BytesIO
import numpy as np
from matplotlib.ticker import FixedLocator,FixedFormatter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from grade254 import load
from peel227 import mode,save,need

INK = "#112F46"
TEAL = "#007B71"
GOLD = "#AC6005"
RED = "#B74628"
GRAY = "#405B72"
PALE = "#DFEAED"
TINT = "#ECF6F5"


def page():
    fig = plt.figure(figsize=(13,7.7),dpi=140,facecolor="white")
    def t(x,y,v,n=10,c=INK,b=False,ha="left"):
        fig.text(x,y,str(v),color=c,weight="bold" if b else "normal",
                 fontsize=n,ha=ha,va="center")
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    def rule(y):
        rect(.045,y,.91,.0017,PALE)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 259"})
        plt.close(fig)
        return data.getvalue()
    return fig,t,rect,rule,finish


def axis(fig,box):
    ax = fig.add_axes(box)
    ax.tick_params(axis="both",labelsize=9,colors=GRAY,length=0,pad=7)
    for k in ax.spines:
        ax.spines[k].set_visible(False)
    ax.grid(True,color=PALE,lw=.7)
    ax.set_axisbelow(True)
    return ax


def phase():
    fig,t,rect,rule,finish = page()
    z = load("phase259.json")
    g = load("compare259.json")
    e = z["envelope"]
    t(.045,.951,"COMPASS    /    259      +      COMPLEX WAVE RECOVERY",10,TEAL,True)
    t(.045,.884,"How far can a magnitude reading carry phase?",24,INK,True)
    t(.045,.829,"The decoder fits 10,240 real log magnitudes on the line \u03c3 = 7.  It then predicts the finite, normalized wave at other complex points.",11,GRAY)
    rule(.793)
    t(.045,.746,"01    Absolute error in the complex value",13,INK,True)
    t(.582,.746,"02    Phase near the origin at \u03c3 = \u00bd",13,INK,True)
    t(.045,.697,"Depth 27 bound",10,TEAL,True)
    t(.195,.697,"Depth 29 bound",10,GOLD,True)
    t(.343,.697,"Worst observed at 27",10,INK,True)
    t(.582,.697,"\u25cf  Issue angle",10,TEAL,True)
    t(.723,.697,"\u00d7  Withhold angle",10,RED,True)
    u = axis(fig,[.094,.299,.418,.342])
    q = axis(fig,[.601,.296,.323,.35])
    keys = sorted(e["rows"],key=F)
    need(keys[0]=="1/2" and keys[1]=="1","Numeric order")
    x = [float(F(k)) for k in keys]
    y = np.array([e["rows"][k]["error"]/e["unit"] for k in keys])
    v = [g["rows"][k]["complex_worst"]/g["unit"] for k in keys]
    u.set_yscale("log")
    u.axhspan(.03,.16,facecolor="#FAEDE8")
    u.axhline(.03,color=RED,ls="--",lw=1.1)
    u.text(7.91,.046,".03 tolerance",color=RED,fontsize=9,ha="right",weight="bold")
    u.plot(x,y,lw=2.3,c=TEAL,marker="o",ms=4)
    u.plot(x,y/4,lw=1.65,c=GOLD,ls="--",marker="s",ms=3)
    u.plot(x,v,ls="none",ms=6,c=INK,marker="D")
    u.set_ylim(1e-13,.16)
    u.set_xlim(.36,8.14)
    u.set_xticks(x,labels=["\u00bd",*map(str,range(1,9))])
    u.yaxis.set_major_locator(FixedLocator([1e-12,1e-9,1e-6,1e-3,.03]))
    u.yaxis.set_major_formatter(FixedFormatter(["10\u207b\u00b9\u00b2","10\u207b\u2079","10\u207b\u2076","10\u207b\u00b3",".03"]))
    u.set_xlabel("Real part \u03c3 of the prediction",size=10,color=GRAY,labelpad=8)
    q.set_xlim(-5,5)
    q.set_ylim(-5,5)
    q.set_aspect("equal",adjustable="box")
    R = (y[0]+1/z["ticks"])/sin(.03)
    need(2.4<R<2.41,"Critical-line radius")
    q.add_patch(plt.Circle((0,0),R,fc="#FCEFE9",ec=RED,lw=1.25,ls="--",zorder=1))
    q.axhline(0,color=GRAY,lw=.6,zorder=1)
    q.axvline(0,color=GRAY,lw=.6,zorder=1)
    n = 0
    for s,tm,i,a,b,_,valid in z["answers"]["0"]["records"]:
        if s=="1/2":
            a,b = a/z["ticks"],b/z["ticks"]
            if max(abs(a),abs(b))>5:
                n += 1
            need(valid==(abs(complex(a,b))>R),"Misplaced point")
            q.scatter(a,b,marker="o" if valid else "x",s=36,color=TEAL if valid else RED,zorder=3)
    q.set_ylabel("Imaginary part of F",fontsize=10,color=GRAY)
    q.set_xlabel("Real part of F",fontsize=10,color=GRAY,labelpad=8)
    t(.045,.205,"At \u00bd the bound falls from .07205 to .01802 with two extra bits.",10.35,INK,True)
    t(.045,.168,"All 315 values at \u00bd passed in replay. At 27 the policy withheld all 315.",9.6,GRAY)
    t(.582,.205,f"Inside radius {R:.3f} the angle guarantee fails.",10.1,INK,True)
    t(.582,.168,f"Clean packet, magnified view. {n} of 63 points lie outside the frame.",9.2,GRAY)
    rule(.129)
    t(.045,.091,"With four noise attacks and a clean control, 265 of 315 angles at \u00bd could be released to .03 radians. Every release passed.",10,TEAL,True)
    t(.045,.049,"Finite Gaussian model, radius 68. The angular channel has order 64. This extrapolation gives no bound for an infinite L-function.",9.3,GRAY)
    return finish()


def depth():
    fig,t,rect,rule,finish = page()
    g = load("grade259.json")
    data = {int(k):v for k,v in g["rows"].items()}
    t(.045,.951,"COMPASS    /    259      +      FINITE GAUSSIAN PRODUCTS",10,TEAL,True)
    t(.045,.884,"The minimum precision for 233 prime differences",23,INK,True)
    t(.045,.828,"Every sufficient depth met a pair of indistinguishable worlds one bit below it. Colours show which decoder achieved that depth.",11,GRAY)
    rule(.79)
    for x,c,key,label in ((.045,GRAY,"base","Original"),(.203,TEAL,"reuse","Same readings, new correction"),(.555,GOLD,"peak","Longer clock")):
        t(x,.744,f"\u25cf  {g['counts'][key]}    {label}",10.5,c,True)
    a = axis(fig,[.086,.316,.552,.357])
    a.axhline(27,lw=1,color=GRAY,ls="--")
    for t0,c in (("base",GRAY),("reuse",TEAL),("peak",GOLD)):
        pts = [(p,r["depth"]) for p,r in data.items() if r["route"]==t0]
        a.scatter(*zip(*pts),c=c,edgecolors="white",s=31,linewidths=.5,zorder=3)
    a.set_xlim(855,4690)
    a.set_ylim(16,32)
    a.set_yticks(list(range(17,32,2)))
    a.set_xlabel("Split prime norm",color=GRAY,fontsize=10,labelpad=7)
    a.set_ylabel("Minimum depth b",color=GRAY,fontsize=10)
    for p,dx,dy in ((3701,-75,-.1),(3853,-75,0),(4001,-60,.95),(4481,0,.95)):
        a.text(p+dx,data[p]["depth"]+dy,str(p),ha="right" if dx else "center",
               va="center",fontsize=8.6,weight="bold",color=INK)
    rect(.685,.284,.269,.402,TINT)
    t(.705,.646,"Measurements at minimum depth",10.5,INK,True)
    t(.705,.596,"Sites",9,GRAY)
    t(.932,.596,"Primes",9,GRAY,False,"right")
    counts = {}
    for row in data.values():
        n = row["sites"]
        counts[n] = 1+counts.get(n,0)
    for i,(n,c) in enumerate(sorted(counts.items())):
        y = .554-.047*i
        t(.705,y,f"{n:,}",11,TEAL if not i else GOLD,True)
        t(.932,y,c,11,INK,True,"right")
    rule(.204)
    t(.045,.159,"One bit can be expensive.",12,INK,True)
    t(.285,.159,"Prime 2837 uses 2,107,390 readings at depth 24. At depth 25 the original 10,240 suffice.",10.5,GRAY)
    t(.045,.102,"Prime 4001",10.5,INK,True)
    t(.162,.102,"The original decoder failed four attacks. Its replacement passed all 70 short tests across 4001 and 4481.",10.5,TEAL)
    t(.045,.048,"Tolerance .03 per signed difference, real part 7, order 64, free weights. The number of clock sites is sufficient. Its minimum is open.",9.25,GRAY)
    return finish()


if __name__=="__main__":
    write = mode()
    save("PHASE259.png",phase(),write)
    save("CLOCK259.png",depth(),write)
