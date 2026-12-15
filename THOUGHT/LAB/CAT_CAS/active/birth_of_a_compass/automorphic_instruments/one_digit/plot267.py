"""Compare the translated linear disk with the transmitted midpoint.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot267.py --check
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
    text(.042,.951,"COMPASS     /     STUDY 267         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 267"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


from fractions import Fraction


def display():
    data = load("shape267.json")
    proof, prices = data["reports"][0], data["summary"]
    test = load("judge267.json")["summary"]
    need(proof["contacts"]==3 and proof["upper"]==prices["linear"],"Disk")
    def point(z):
        return np.array([float(Fraction(c))/1e6 for c in z])
    center = point(proof["center"])
    tri = np.array([point(z)-center for z in proof["triple"]])
    radius = proof["upper"]/1e6
    fig,t,bar,finish = layout("COMPLEX ZEROS",
        "A tighter midpoint from the same 92 readings",
        "Finite Primon model     /     Two zeros near 0.75 + 10i     /     All distances in millionths of a complex unit")
    t(.042,.753,"Worst triangle allowed by the seven linear strips",12,INK,True)
    ax = axis(fig,[.068,.260,.352,.446])
    ax.set_aspect("equal")
    ax.set(xlim=(-36,36),ylim=(-36,36),xticks=[-30,-15,0,15,30],yticks=[-30,-15,0,15,30])
    ax.set_xlabel("Real displacement from center",color=GRAY,labelpad=8)
    ax.set_ylabel("Imaginary displacement",color=GRAY,labelpad=8)
    ax.add_patch(Circle((0,0),radius,ec=TEAL,fc=TINT,lw=2))
    ax.fill(*tri.T,color=INK,alpha=.09)
    ax.plot(*tri[[0,1,2,0]].T,"o-",lw=1.6,ms=6,color=INK)
    ax.scatter([0],[0],color=RED,marker="+",s=100,lw=2,zorder=4)
    ax.plot([0,0],[0,-radius],ls="--",lw=1.3,color=RED)
    ax.text(2,-17,f"{radius:.6f}",color=RED,weight="bold",size=10)
    t(.494,.753,"What the observer can guarantee",12,INK,True)
    t(.494,.701,"Worst-case error",10,GRAY)
    t(.946,.701,"Radius",10,GRAY,False,"right")
    for i,(label,value,color) in enumerate((
        ("Previous point estimate",62022431,GRAY),
        ("Linear center with full remainder",prices["plain"],GRAY),
        ("Center with quadratic correction",prices["corrected"],TEAL),
        ("Existence bound only",prices["mixed"],GOLD),
        ("Lower bound from two waves",30989047.5,INK))):
        y = .643-.064*i
        bar(.494,y+.031,.452,.0014,PALE)
        t(.494,y,label,11,color,i==2)
        t(.946,y,f"{value/1e6:.7f}" if i==4 else f"{value/1e6:.6f}",11,color,True,"right")
    t(.494,.300,"Could one real packet force the worst triangle?",11,INK,True)
    t(.494,.257,"The test found three compatible waves. Two determined",10,GRAY)
    t(.494,.223,f"their disk, with radius at most {test['triple']['upper']/1e6:.6f}. The strips allow",10,GRAY)
    t(.494,.189,"translations that may be impossible for a shared packet.",10,GRAY)
    t(.062,.112,f"{test['passed']} of {test['checks']} midpoint checks passed",12,TEAL,True)
    t(.36,.112,f"Maximum measured error bound   {test['worst']/1e6:.6f}          |          10 packets          |          0 refusals",10,INK)
    t(.042,.038,"Study 267     /     Frozen 76-level archive     /     Linear geometry and simulated log readings     /     Individual root locations remain open",9,GRAY)
    return finish()


if __name__=="__main__":
    save("DISK267.png",display(),mode())
