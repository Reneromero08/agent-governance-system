"""Draw the three-strip obstruction and the two rounding experiments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from fractions import Fraction as Q
from math import atan2
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,AMBER,PAPER
from figure229 import finish
from bound235 import load
from peel227 import mode,save
from matplotlib.patches import Polygon


def poly(ax,points,color,alpha):
    v = [(float(Q(x))*1000,float(Q(y))*1000) for x,y in points]
    ax.add_patch(Polygon(sorted(v,key=lambda p:atan2(
        p[1]-sum(b for a,b in v)/len(v),p[0]-sum(a for a,b in v)/len(v))),
        facecolor=color,edgecolor=color,lw=.6,alpha=alpha))


def chart():
    g = load("helly237.json")["proof"]
    r = g["orientations"][1]["rows"][0]
    scores = load("rate237.json")["rates"]
    fig,put = sheet("GAUSSIAN PRIME PAIRS     /     237",
        "Every pair fits. All three together rule out the mirror.",
        "The same row assignment survives every pair of probes. The reversed frame needs a single point inside all three regions.")
    put(.049,.696,"Fresh 12     /     reversed frame",13,INK,True)
    put(.049,.643,"Each shaded region satisfies two probes. The third excludes it.",10,QUIET)
    ax = fig.add_axes([.097,.313,.355,.285])
    ax.set(xlim=(57.69,61.20),ylim=(-30,15))
    ax.set_xticks([58,59,60,61])
    ax.set_yticks([-30,-20,-10,0,10])
    ax.set_axisbelow(True)
    ax.grid(c=LINE,lw=.65)
    ax.set_xlabel("Difference at 2 + i   (thousandths)",labelpad=6)
    ax.set_ylabel("At 3 + 2i   (thousandths)",labelpad=4)
    for points,color in zip(r["pairs"],(TEAL,BLUE,AMBER)):
        poly(ax,points,color,.32)
    for j,(c,l,h) in enumerate(r["bands"]):
        x = (57.832448918,61.3)
        y = [1e-21*(l if j==0 else h)-c*t/1e12 for t in x]
        ax.plot(x,y,color=INK,lw=1.1,alpha=.84)
    ax.text(60.48,1.8,"1 + 6",color=BLUE,size=10,ha="center",weight="bold")
    ax.text(60.1,-21,"2 + 6",color=INK,size=10,ha="center",weight="bold")
    ax.annotate("1 + 2",xy=(58.13,-7.87),xytext=(58.10,3.9),color=TEAL,size=10,
                ha="center",weight="bold",arrowprops=dict(arrowstyle="->",color=TEAL,lw=1.1))
    put(.517,.696,"How finely must the observer remember?",12.6,INK,True)
    put(.517,.643,"Extra contradictions detected across three earlier cases",10,QUIET)
    bx = fig.add_axes([.553,.313,.376,.252])
    bx.set(xlim=(1,16),ylim=(-.15,3.19))
    bx.set_xticks([1,4,7,10,11,12,13,14,16])
    bx.set_yticks([0,1,2,3])
    bx.grid(axis="y",c=LINE,lw=.9)
    bx.set_xlabel("Bits per stored endpoint   /   range from -4 to 4",labelpad=6)
    for key,color,ls in (("online",TEAL,"-"),("both",BRICK,"--")):
        a = [sum(s["clean"][key][i]-s["clean"][key][0] for s in scores.values()) for i in range(1,17)]
        bx.step(range(1,17),a,where="post",lw=2.4,ls=ls,color=color)
        idx = [i for i in range(1,16) if a[i]!=a[i-1]]
        bx.scatter([i+1 for i in idx],[a[i] for i in idx],color=color,s=25,zorder=4)
    put(.526,.59,"Round stored interval only",9.8,TEAL,True)
    put(.773,.59,"Round both intervals",9.8,BRICK,True)
    put(.049,.133,"The three probes impose incompatible bounds on x. Probes 1 and 2 need x at most 0.058646. Probes 1 and 6 need x at least 0.059779.",10.1,INK,True)
    put(.049,.071,"Left shows a zoom of the only such example in 32,256 retrospective comparisons. Right uses Fresh 75, Faint 74 and Replay 38.",10.1,QUIET)
    return finish(fig)


if __name__=="__main__":
    save("GEOMETRY237.png",chart(),mode())
