"""Render the common observations and the mixed complex bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from io import BytesIO
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from plot259 import axis,INK,TEAL,RED,GRAY,PALE,TINT,GOLD
from grade254 import load
from peel227 import mode,save,need


def layout(section,title,subtitle):
    fig = plt.figure(figsize=(13.5,8.1),dpi=144,facecolor="white")
    def text(x,y,s,n=10,c=INK,b=False,ha="left"):
        fig.text(x,y,s,color=c,weight="bold" if b else "normal",fontsize=n,
                 ha=ha,va="center")
    def bar(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    text(.042,.951,"COMPASS     /     STUDY 266         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 266"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


def schedule():
    direct = load("direct266.json")
    p = load("pin266.json")
    target = load("joint266.json")["target"]/1e6
    figs = layout("IDENTICAL READINGS",
                  "One shared shift changes the verdict at 91 readings",
                  "Each dot is a pair of waves that can yield identical log readings within the noise limit.")
    fig,t,bar,finish = figs
    t(.043,.743,"Midpoint distance in the complex plane",13,INK,True)
    t(.043,.691,"Open circle    Opposite changes",10,GRAY)
    t(.271,.691,"Solid dot    Shared shift added",10,TEAL,True)
    t(.503,.691,"Bar    Proved upper limit",10,INK)
    t(.734,.743,"Bounds in millionths",13,INK,True)
    for x,word in zip([.734,.822,.905],["Lower","Upper","Result"]):
        t(x,.689,word,10,GRAY,True)
    ax = fig.add_axes([.128,.246,.565,.398])
    ax.set(xlim=(61.79,62.156),ylim=(-.5,4.5),yticks=[],xticks=np.arange(61.8,62.16,.05))
    ax.tick_params(colors=GRAY,length=0,pad=8)
    ax.grid(axis="x",c=PALE,zorder=-2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(target,color=GOLD,lw=1.7,ls="--",zorder=0)
    for i,row in enumerate(direct["records"]):
        pair,control = row["results"]
        y = 4-i
        left,x = [v["lower"]/1e6 for v in (control,pair)]
        top = min(r["check"]["summary"]["joint"] for r in p["trials"] if r["case"]==i)/1e6
        if i==p["summary"]["case"]:
            top = p["summary"]["upper"]/1e6
        color = TEAL if top<=target else RED
        need(left<x<=top and (top<=target or x>target),"Order")
        ax.plot([left,x],[y,y],color=color,lw=2.6)
        ax.plot([x,top],[y,y],color=INK,lw=1.2,ls=":")
        ax.scatter([left],[y],facecolors="white",edgecolors=color,s=67,lw=1.9,zorder=4)
        ax.scatter([x],[y],color=color,s=72,zorder=5)
        ax.plot([top,top],[y-.14,y+.14],color=INK,lw=2.2)
        pos = .246+.398*(4.5-i)/5
        t(.043,pos,("93","92 A","92 B","91 A","91 B")[i],12,color,i==1 or i==3)
        t(.734,pos,f"{x:.6f}",10,INK)
        t(.822,pos,f"{top:.6f}",10,INK)
        t(.905,pos,"Pass" if top<=target else "Fails",10,color,True)
    t(.043,.182,"The dashed line marks the maximum permitted distance between compatible midpoints, 62.025793 millionths.",10,GOLD)
    t(.056,.111,"91 A",12,RED,True)
    t(.127,.111,"The centered pair stays below the limit at 61.995. Moving both waves together takes it past the limit to 62.050.",11,INK)
    t(.043,.038,"Finite double-zero model    /    92 A is the delivered packet. Two failed schedules leave other 91-reading plans open.",9,GRAY)
    return finish()


def plane():
    from itertools import combinations
    cert = load("pick266.json")["certificate"]
    lines = cert["methods"]["joint"]
    s = cert["summary"]
    target = load("joint266.json")["target"]/1e6
    fig,t,bar,finish = layout("THE COMPLEX PLANE",
         "Seven directions certify the same 92 readings",
         "Any difference between compatible midpoints must fit the projection bounds, plus a small allowance for higher orders.")
    phi = np.array([int(i)*np.pi/256 for i in lines["strips"]])
    A = np.column_stack([np.cos(phi),np.sin(phi)])
    b = np.array(list(lines["strips"].values()))/1e6
    points = []
    for i,j in combinations(range(len(phi)),2):
        for sign in (1,-1):
            v = np.linalg.solve(A[[i,j]],[b[i],sign*b[j]])
            if (abs(A@v)<=b+1.e-8).all():
                points.extend([v,-v])
    need(len(points)==lines["vertices"],"Hull")
    v = np.array(points)
    v = v[np.argsort(np.arctan2(v[:,1],v[:,0]))]
    tip = v[v[:,0]>0]
    x,y = tip[np.argmax(np.linalg.norm(tip,axis=1))]
    t(.043,.75,"First two orders, in millionths",13,INK,True)
    ax = fig.add_axes([.067,.251,.369,.445])
    ax.set_aspect("equal")
    ax.set(xticks=[-60,-30,0,30,60],yticks=[-60,-30,0,30,60],xlim=(-72,72),ylim=(-68,68))
    ax.tick_params(colors=GRAY,labelsize=9,length=0)
    ax.set_xlabel("Real difference",fontsize=10,color=GRAY)
    ax.set_ylabel("Imaginary difference",fontsize=10,color=GRAY)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.add_patch(Circle((0,0),target,fc="none",ls="--",ec=GOLD,lw=1.8))
    ax.fill(*v.T,color="#C7E9E4",ec=TEAL,lw=1.6)
    ax.axhline(0,color=GRAY,alpha=.5,lw=.9)
    ax.axvline(0,color=GRAY,alpha=.5,lw=.9)
    ax.scatter(*v.T,s=18,c=TEAL,zorder=4)
    ax.plot([0,x],[0,y],lw=2.2,color=INK)
    ax.scatter([x],[y],s=48,c=RED,zorder=5)
    ax.text(0,17,"14 corners",color=INK,ha="center",fontsize=11,weight="bold")
    t(.372,.747,"Dashed circle",9,GOLD,True,"right")
    t(.454,.747,"target",9,GOLD,False,"right")
    bar(.473,.192,.001,.571,PALE)
    t(.506,.75,"What each proof can guarantee",13,INK,True)
    t(.506,.701,"Maximum distance in millionths, including higher orders",10,GRAY)
    names = ("Separate orders","Mixed term","Combine signed slopes","Share the same box")
    for i,(name,key) in enumerate(zip(names,("original","triangle","secant","joint"))):
        y = .632-i*.072
        val = s[key]/1e6
        t(.506,y,name,11,INK,i==3)
        t(.839,y,f"{val:.6f}",11,INK,i==3,"right")
        t(.949,y,"Pass" if val<=target else "Open",11,TEAL if val<=target else GOLD,True,"right")
    bar(.506,.363,.45,.0015,PALE)
    t(.506,.315,"Room left under the limit",11,INK,True)
    t(.949,.315,f"{target-s['joint']/1e6:.6f}",14,TEAL,True,"right")
    t(.506,.254,"A shared displacement leaves less room for difference.",10,GRAY)
    t(.506,.219,"Using that fact closes the last gap in the proof.",10,GRAY)
    t(.057,.114,"92 readings",11,TEAL,True)
    t(.206,.114,"The red corner reaches 62.019444. Adding 0.002985 for all higher orders gives 62.022429.",11,INK)
    t(.043,.039,"The polygon encloses possible differences. Its corners need not be achievable. Open means the bound alone cannot decide.",9,GRAY)
    return finish()


if __name__=="__main__":
    write = mode()
    for name,make in (("SHIFT266.png",schedule),("PLANE266.png",plane)):
        save(name,make(),write)
        print("Checked",name,flush=True)
