"""Plot the proved angular bands, the fixed-count search and the orientation control.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import numpy as np
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from peel227 import HERE,mode,save


def data(key):
    return json.loads((HERE/(key+"232.json")).read_bytes())


def trade():
    bands = data("bound")["rows"]
    grid = data("sparse")["results"]
    fig,put = sheet("FINITE ANGLES     /     10 PPM",
                    "How far must the Compass turn?",
                    "At a lower height, separating two conjugate primes can require a larger angular index. More readings can help.")
    put(.049,.697,"Minimum angular range",13.3,INK,True)
    put(.049,.648,"Eight exact intervals and one open range",10.3,QUIET)
    put(.568,.697,"Working designs by reading count",13.3,INK,True)
    put(.568,.648,"Largest |n| used at a single height",10.3,QUIET)
    ax = fig.add_axes([.114,.292,.385,.300])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6500,80)
    ax.set_ylim(52,1850)
    ax.set_xticks([4550,2300,1060,560,115],[".0304",".0282",".02695",".02645",".026"])
    ax.set_yticks([72,112,200,396,896,1372],["72","112","200","396","896","1,372"])
    ax.tick_params(labelsize=9.2,pad=5)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=LINE,linewidth=.75)
    ax.set_xlabel("Allowed height  T",labelpad=7)
    ax.set_ylabel("Peak |n|",labelpad=3)
    for row in bands:
        low,high = row["lower"],row["upper"]
        a,b = high["height"]-25885,low["through"]-25885
        n,m = 4*(low["hidden"]+1),4*high["cap"]
        if n==m:
            ax.plot([a,b],[n,m],lw=4,color=TEAL,solid_capstyle="round")
            ax.scatter([a,b],[n,m],s=22,color=TEAL,zorder=4)
        else:
            ax.plot([a,b],[n,m],lw=2,color=BRICK)
            ax.scatter([a,b],[n,m],s=38,marker="s",color=BRICK,zorder=4)
            ax.text(190,1110,"896 to 1,372",color=BRICK,ha="right",va="center",size=10.4,weight="bold")
    ax.annotate("92 at .029",xy=(3115,92),xytext=(5000,278),color=TEAL,weight="bold",size=10,
                arrowprops=dict(arrowstyle="-",color=TEAL,shrinkB=6,lw=.9))
    xs = [.568,.734,.835,.936]
    for x,v in zip(xs,("Height","4","6","8"),strict=True):
        put(x,.582,v,10.8,QUIET,True,ha="left" if x==xs[0] else "right")
    for i,t in enumerate((1000000,500000,200000,100000,50000)):
        y = .525-.064*i
        put(xs[0],y,"%.2f"%(t/1e6),11.4,INK)
        for x,k in zip(xs[1:],("4","6","8"),strict=True):
            v = grid[k][str(t)]["ceiling"]
            put(x,y,format(v,",") if v else "\u2014",12,TEAL if k=="8" else BLUE if v else QUIET,
                bool(v),ha="right")
    put(.049,.139,"LEFT",9.8,TEAL,True)
    put(.11,.139,"Log spacing above .025885. Gaps remain open. The teal intervals allow any finite number of readings.",10.5)
    put(.049,.085,"RIGHT",9.8,BLUE,True)
    put(.11,.085,"Search results only. A dash means no certificate found. An earlier four-reading design reaches 168 at height 1.",10.5)
    return finish(fig)


def orientation():
    results = data("grade")["results"]
    match = data("match")["results"]
    fig,put = sheet("ORIENTATION     /     48 PRODUCTS",
                    "Every identity matched. Both prime labels flipped.",
                    "At height .029, reverse the angular labels on the same 30 readings. The two split weights exchange places.")
    d = data("grade")["refs"]["fresh"]
    g = data("blind")["predictions"]["23"]["fresh"]
    want = np.array([(v[1][0]-v[2][0])/1e12 for v in d])
    put(.049,.695,"Signed difference between the two weights",13.2,INK,True)
    ax = fig.add_axes([.115,.302,.342,.333])
    ax.set(xlim=(-4.2,4.2),ylim=(-4.2,4.2),xticks=range(-4,5,2),yticks=range(-4,5,2))
    ax.grid(color=LINE)
    ax.set_axisbelow(True)
    ax.set_xlabel("Reference difference",labelpad=7)
    ax.set_ylabel("Estimated difference",labelpad=5)
    for i,c,j in ((0,TEAL,1),(-1,BRICK,-1)):
        vals = [(v[i][1]-v[i][2])/1e12 for v in g]
        ax.plot([-4,4],[-4*j,4*j],color=c,lw=1,zorder=1)
        ax.scatter(want,vals,s=28,color=c,edgecolors=PAPER,linewidths=.5,zorder=2)
    put(.532,.695,"What the score saw",13.2,INK,True)
    put(.532,.616,"Task",10.6,QUIET,True)
    put(.789,.616,"Original",10.6,TEAL,True,ha="right")
    put(.922,.616,"Reversed",10.6,BRICK,True,ha="right")
    for i,label in enumerate(("Identities retrieved","Ordered split weights","Weight at 1+i")):
        y = .535-.106*i
        put(.532,y,label,10.5,INK)
        col = results["23"]["fresh"]
        x = match["23"]["fresh"]
        raw = (48,sum(col["clean"]["hits"][1:]),col["clean"]["hits"][0])[i]
        rev = (x["correct"],sum(col["reversed"]["hits"][1:]),col["reversed"]["hits"][0])[i]
        count = (48,96,48)[i]
        put(.789,y,f"{raw}/{count}",13,TEAL,True,ha="right")
        put(.922,y,f"{rev}/{count}",13,BRICK,True,ha="right")
    put(.049,.139,"CONTROL",9.8,BRICK,True)
    put(.144,.139,"Exchange the reference labels as well and all 96 split weights pass again. The target tolerance is .03.",10.5)
    put(.049,.085,"SCOPE",9.8,BLUE,True)
    put(.144,.085,"The reversal was registered. Nearest-neighbor retrieval on the centered log readings was checked afterward.",10.5)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for name,plot in (("BAND232.png",trade),("ORIENT232.png",orientation)):
        save(name,plot(),write)
