"""Plot exact separate-recorder costs and the noise window for a collective rotation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
import numpy as np

from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from bound235 import load
from peel227 import mode,need,save


def costs():
    keys = [("original","mix"),("single","mix_single"),("wide","mix_wide")]
    data = load("cost240.json")["bounds"]
    records = dict(load("match240.json")["records"])
    records.update({"mix_"+k:d for k,d in load("extend240.json")["records"].items()})
    fig,put = sheet("LINK COST     /     240",
        "The same waves can cost 36, 18 or 12 message pairs",
        "Two separate recorders must link three packets. Changing which prime contrasts they measure changes how much they must send.")
    put(.049,.696,"Minimum number of message pairs",12.6,INK,True)
    put(.049,.642,"4,960 new triples",10.4,BLUE,True)
    put(.221,.642,"31,744 mixed triples",10.4,TEAL,True)
    ax = fig.add_axes([.125,.251,.349,.35])
    for j,(color,offset) in enumerate(((BLUE,.162),(TEAL,-.162))):
        for i,pair in enumerate(keys):
            d = data[pair[j]]
            need(d["lower"]==d["upper"],"Open cost")
            a,b = d["upper"]
            y = 2-i+offset
            ax.barh(y,a*b,.264,color=color)
            ax.text(a*b+.6,y,str(a*b),color=color,va="center",fontsize=11,weight="bold")
    ax.set_yticks([2,1,0],["0 + 5","7","7 + 6"],fontsize=11,color=INK,weight="bold")
    ax.set_xlim(0,40)
    ax.set_ylim(-.5,2.5)
    ax.set_xticks([])
    for x in range(0,37,6):
        ax.axvline(x,zorder=0,color=LINE,lw=.6)
    put(.049,.232,"Each row uses the same choice of probes on both groups.",9.5,QUIET)
    put(.517,.696,"When does one parity bit fall short?",12.6,INK,True)
    put(.517,.642,"Mixed triples. The y recorder sends one of six permutations.",10.3,QUIET)
    xx = [.522,.709,.878]
    for x,t in zip(xx,("Probes","No guarantee","Actual ties"),strict=True):
        put(x,.566,t,10.6,QUIET,True,ha="left" if x==xx[0] else "center")
    for i,((_,k),name) in enumerate(zip(keys,("0 + 5","7","7 + 6"),strict=True)):
        d = records[k]
        y = .492-i*.080
        put(xx[0],y,name,12,INK,True)
        for x,w in zip(xx[1:],d["scores"]["split"],strict=True):
            value = d["n"]-w
            put(x,y,str(value),14,BRICK if value else TEAL,True,ha="center")
    put(.517,.248,"A possible tie can hide behind a correct actual reply.",10.2,QUIET)
    put(.049,.138,"Switching from 0 + 5 to 7 + 6 cuts the message space by two thirds at the same probe count.",12.1,INK,True)
    put(.049,.086,"On probes 7 and 6, x sends parity and y identifies one of six permutations. All 31,744 mixed histories are covered.",10.6)
    put(.049,.039,"Fixed separate rank codes on measured lists, conditional scalar errors. Triples reuse 32 new and 32 earlier numerical Picard lifts.",9.3,QUIET)
    return finish(fig)


def window():
    values = [[float(Q(x)) for x in row] for row in load("cost240.json")["hexagon"]]
    c,d,label,swap,_ = np.array(values).T
    need(np.all(swap<=.5),"Swap bound")
    fig,put = sheet("TOMOGRAPHY     /     240",
        "A rotation can hide when every swap is visible",
        "Two possible triples share the same x list, y list and sums. A second probe measures y + c x. How much error can hide the difference?")
    put(.049,.697,"Two triples, one set of sums",12.6,INK,True)
    put(.049,.644,"Original",10.7,TEAL,True)
    put(.159,.644,"Rotated",10.7,BRICK,True)
    ax = fig.add_axes([.061,.288,.255,.316])
    ax.set_aspect("equal")
    ax.set_xlim(-.25,2.25)
    ax.set_ylim(-.25,2.25)
    for z in (1,2,3):
        ax.plot([-.25,2.25],[z+.25,z-2.25],c=QUIET,ls=":",lw=.95)
    ax.plot([0,0,1,2,2,1,0],[1,2,2,1,0,0,1],color=LINE,lw=2.3,zorder=1)
    ax.scatter([0,1,2],[1,2,0],s=94,c=TEAL,ec=PAPER,lw=1,zorder=3)
    ax.scatter([0,1,2],[2,0,1],s=90,c=BRICK,marker="D",ec=PAPER,lw=1,zorder=3)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_ylabel("y",rotation=0,labelpad=10)
    ax.set_xlabel("x",labelpad=0)
    put(.399,.697,"Minimum shared error per reading",12.6,INK,True)
    put(.399,.644,"Rotation, anonymous",10.4,TEAL,True)
    put(.604,.644,"Rotation, y linked",10.4,BLUE,True)
    put(.802,.644,"Swap, anonymous",10.4,BRICK,True)
    ax = fig.add_axes([.432,.307,.51,.287])
    ax.plot(c,np.maximum(1,label),color=BLUE,lw=2.1)
    ax.plot(c,d,color=TEAL,lw=2.5)
    ax.fill_between(c,d,.5,where=d<=.5,color=TEAL,alpha=.22,lw=0)
    ax.axhline(.5,color=BRICK,lw=1.65,ls="--")
    ax.set_xlim(-.65,1.65)
    ax.set_ylim(-.04,1.70)
    ax.set_yticks([0,.5,1,1.5])
    ax.set_xticks([-.5,0,.5,1,1.5])
    ax.grid(axis="x",color=LINE,lw=.65)
    ax.set_xlabel("Second slope c",labelpad=4)
    ax.scatter([1.2],[.2],c=TEAL,edgecolors=PAPER,s=47,zorder=4)
    ax.annotate("(1.2, 0.2)",(1.2,.2),xytext=(18,-6),textcoords="offset points",
                va="center",color=TEAL,weight="bold",fontsize=9.4)
    put(.049,.14,"Inside the shaded regions only the three-way exchange can hide.",12.3,INK,True)
    put(.049,.087,"At slope 1.2 it takes 0.2 error per reading to hide the rotation. Keeping the y labels raises the threshold to 1.2.",10.65)
    put(.049,.039,"Synthetic control. Exact x and y lists, first slope 1, independent errors on both probes. The dashed swap threshold is excluded.",9.4,QUIET)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    save("HORIZON240.png",costs(),write)
    save("HEXAGON240.png",window(),write)
