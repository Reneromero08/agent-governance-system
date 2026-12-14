"""Render the third-probe test and the two memory counts from the receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from math import log2
from matplotlib.colors import ListedColormap
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,AMBER,PAPER,SKY
from figure229 import finish
from capacity238 import table
from bound235 import load
from peel227 import save,mode


def forecast():
    v = load("grade238.json")
    p = v["primary"]
    d = load("replay238.json")["fresh12"]
    fig,put = sheet("THIRD PROBE     /     238",
        "Choosing the next prime measurement",
        "Two probes left 62 of 192 directions open. The Compass chose a third probe before seeing any of the six possible replies.")
    put(.049,.696,"Fresh trials    /    extra directions resolved",13.1,INK,True)
    put(.049,.639,"Every choice costs three pairs of angular readings.",10.4,QUIET)
    put(.543,.696,"Fresh 12    /    earlier example",13.1,INK,True)
    put(.543,.639,"What probe 7 could report after probes 1 and 2",10.4,QUIET)
    ax = fig.add_axes([.229,.308,.225,.285])
    def score(name):
        return sum(v["totals"][k]["nominal"]["policy"][name] for k in ("balanced","faint"))
    series = (("Uniform choice",float(Q(p["uniform"])),QUIET),
              ("Best fixed probe",max(p["fixed"]),QUIET),
              ("Clean exposure",score("clean"),BLUE),
              ("Reply exposure",score("reply"),BLUE),
              ("Signed gap",p["chosen"],TEAL),("Hindsight ceiling",p["available"],LINE))
    for i,(name,n,c) in enumerate(series):
        y = 5-i
        ax.barh(y,n,color=c,height=.49)
        ax.text(-.85,y,name,ha="right",va="center",fontsize=10.0,
                color=TEAL if name=="Signed gap" else INK,weight="bold" if name=="Signed gap" else "normal")
        ax.text(n+.55,y,f"{n:g}",va="center",fontsize=10.5,color=INK,weight="bold")
    ax.set(yticks=[],xlim=(0,19),xticks=[0,4,8,12,16],ylim=(-.55,5.55))
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=LINE,lw=.65)
    ax.set_xlabel("Additional directions",labelpad=6)
    b = fig.add_axes([.616,.308,.324,.285])
    b.set(xlim=(-4,4),xticks=range(-4,5,2),ylim=(-.5,2.5),yticks=[2,1,0],
          yticklabels=["Lowest","Middle","Highest"])
    b.grid(axis="x",color=LINE,lw=.65)
    b.set_axisbelow(True)
    b.set_xlabel("Predicted contrast, sorted by value",labelpad=6)
    for (key,rows),c,dy in zip(d["forecasts"]["7"],(TEAL,BRICK),(.14,-.14)):
        lows,highs = [sorted(u/1e12 for u in r) for r in zip(*rows)]
        for i,(l,h) in enumerate(zip(lows,highs)):
            b.plot([l,h],[2-i+dy]*2,color=c,lw=8,solid_capstyle="butt")
    b.scatter([v/1e12 for v in sorted(d["actual"]["7"])],[2.14,1.14,.14],
              color=INK,s=44,zorder=5,edgecolor=PAPER,linewidth=1)
    put(.049,.233,"9 decisions guaranteed in advance, 8 more resolved by the reply.",9.2,TEAL,True)
    put(.554,.233,"Forward",9.6,TEAL,True)
    put(.69,.233,"Reversed",9.6,BRICK,True)
    put(.825,.233,"\u25cf   Observed",9.6,INK,True)
    put(.049,.133,"No single remaining probe resolved the other 45 cases. Coordinate boxes tied the polygons on these trials.",11.2,INK,True)
    put(.049,.074,"Gaussian character model, nominal readings. The right panel reuses earlier data. The two possible middle readings never overlap.",10,QUIET)
    return finish(fig)


def memory():
    d = load("capacity238.json")
    _,_,inner,outer = table(d["n"],d["unit"],d["p"],d["q"],d["errors"])
    img = [[((u>>j)&1)+((v>>j)&1) for u,v in zip(inner,outer)] for j in range(d["n"])]
    fig,put = sheet("EXACT MEMORY     /     238",
        "Why the observer needs exactly 497 bits",
        "The two projections share a hidden pair of prime weights. Many combinations of the two readings are impossible.")
    put(.049,.694,"One row    /    admissible readings",13.3,INK,True)
    put(.541,.694,"Three rows    /    required code space",13.3,INK,True)
    put(.049,.638,"Grid of minimum reported values, 256 \u00d7 256 cells",10.5,QUIET)
    put(.541,.638,"Both counts fall between the same two powers of two.",10.5,QUIET)
    a = fig.add_axes([.128,.311,.304,.28])
    m,n = [x/1e12 for x in d["limits"]]
    a.imshow(img,cmap=ListedColormap(["#E6EAE8",AMBER,TEAL]),origin="lower",aspect="auto",
             interpolation="nearest",extent=(-m,m,-n,n))
    a.set(xticks=[-6,-3,0,3,6],yticks=[-100,-50,0,50,100])
    a.set_xlabel("Probe 1",labelpad=5)
    a.set_ylabel("Probe 7",labelpad=5)
    put(.049,.23,"Inside",10,TEAL,True)
    put(.144,.23,"Boundary",10,BRICK,True)
    put(.27,.23,"Impossible",10,QUIET,True)
    b = fig.add_axes([.564,.328,.357,.235])
    b.set(xlim=(495.945,497.055),ylim=(0,1),xticks=[496,496.25,496.5,496.75,497],
          xticklabels=["496","496.25","496.5","496.75","497"],yticks=[])
    b.axvline(496,color=QUIET,lw=1)
    b.axvline(497,color=QUIET,lw=1)
    l,h = log2(d["lower"]),log2(d["upper"])
    b.plot([496,497],[.49,.49],color=LINE,lw=2)
    b.plot([l,h],[.49,.49],color=TEAL,lw=4)
    b.scatter([l,h],[.49,.49],c=[BLUE,TEAL],s=66,zorder=4,edgecolor=PAPER)
    b.text(l,.79,"Distinguishable histories",ha="center",color=BLUE,fontsize=10.5,weight="bold")
    b.text(l,.63,f"{l:.4f}",ha="center",color=BLUE,fontsize=10.4)
    b.text(h-.01,.28,f"{h:.4f}",ha="right",color=TEAL,fontsize=10.4)
    b.text(h-.01,.1,"Constructed code",ha="right",color=TEAL,fontsize=10.5,weight="bold")
    b.set_xlabel("Base-two logarithm of the count",labelpad=6)
    put(.543,.23,"496 bits fail. The encoder fits inside 497 bits.",10.5,INK,True)
    put(.049,.135,"The encoder restored every endpoint after all 13,184 replayed updates.",11.6,INK,True)
    put(.049,.076,"Fixed-length record, two probes, three rows, trillionth ticks. Preserves future feasibility in the free scalar model. Decoder excluded.",10,QUIET)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for name,f in (("PREDICT238",forecast),("CAPACITY238",memory)):
        save(name+".png",f(),write)
        print(name)
