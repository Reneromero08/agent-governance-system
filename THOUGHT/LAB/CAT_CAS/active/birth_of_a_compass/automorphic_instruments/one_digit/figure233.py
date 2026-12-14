"""Plot paired query limits and sign coverage with a single orientation message.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import numpy as np
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from peel227 import HERE,mode,save


def data(key):
    return json.loads((HERE/(key+"233.json")).read_bytes())


def pairs():
    cert = data("certify")
    bound = data("instrument")["alice"]
    fig,put = sheet("GAUSSIAN GAS     /     HEIGHT  .05",
                    "Four pairs suffice. Three can always be fooled.",
                    "Each pair reads opposite angles. Recover three ordered weights within .03, with 10 ppm noise and an unknown gain.")
    put(.049,.694,"Three pairs through index 632",13.2,INK,True)
    put(.049,.642,"Every triple permits two incompatible answers.",10.6,QUIET)
    put(.049,.539,f'{cert["triples"]:,}',27,BRICK,True)
    put(.286,.539,str(cert["uncovered"]),27,BRICK,True)
    put(.049,.474,"triples checked",10.5,QUIET)
    put(.286,.474,"exceptions",10.5,QUIET)
    for i,(n,label) in enumerate(((cert["even"],"triples hide the ramified weight"),
                                  (cert["triples"]-cert["even"],"triples hide a split weight"))):
        y = .388-.062*i
        put(.139,y,f"{n:,}",11.5,INK,True,ha="right")
        put(.156,y,label,10.6)
    put(.049,.250,"A free reading at zero still leaves the ambiguity.",10.4,QUIET)
    put(.504,.694,"Four pairs through index 396",13.2,INK,True)
    sites = sorted({4*abs(m) for m,_ in bound["design"]["row"]})
    put(.504,.642,"Read  "+"     ".join(f"\u00b1{n}" for n in sites)+"     at the same height.",10.6,QUIET)
    ax = fig.add_axes([.582,.319,.354,.268])
    g = data("grade")
    b = data("blind")
    price = bound["bounds"]
    labels = ("1 + i","2 + i","2 \u2212 i")
    for k in range(3):
        worst = []
        for item,reference in zip(b["groups"]["fresh"],g["refs"]["fresh"],strict=True):
            a,c = reference["triple"][k]
            worst.append(max(max(row[k]-a,c-row[k]) for row in item["alice"])/1e12)
        err = price["ram"] if not k else price["history"][-1]
        y = 2-k
        ax.plot([0,err/1e18],[y,y],lw=7.2,c=LINE,solid_capstyle="round")
        ax.plot(err/1e18,y,"|",ms=14,mew=2.0,c=BLUE)
        ax.scatter(sorted(worst),y+.14*np.sin(np.arange(len(worst))*2.4),
                   s=11,color=TEAL,edgecolor=PAPER,linewidth=.25,zorder=3)
    ax.set_yticks([2,1,0],labels,fontsize=10.8,color=INK)
    ax.set_xlim(-.0002,.031)
    ax.set_ylim(-.52,2.52)
    ax.set_xticks([0,.01,.02,.03],["0",".01",".02",".03"])
    ax.axvline(.03,c=BRICK,ls="--",lw=1.3)
    ax.grid(axis="x",color=LINE,lw=.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Worst absolute error in five trials per product",labelpad=7)
    put(.049,.136,"EVIDENCE",9.8,TEAL,True)
    put(.152,.136,"Green dots show 48 new products per weight. Blue marks give uniform upper bounds. All 144 targets passed.",10.4)
    put(.049,.083,"LIMIT",9.8,BRICK,True)
    put(.152,.083,"The minimum counts distinct nonzero magnitudes. Six readings at four or more magnitudes remain open.",10.4)
    return finish(fig)


def anchor():
    g = data("grade")
    obs = data("blind")["groups"]["fresh"]
    scores = g["results"]["fresh"]["bob"]
    fig,put = sheet("ORIENTATION     /     TWO READERS",
                    "One shared bit aligns two views",
                    "The readers share an asymmetric reference and no angular magnitudes. A single reversal applies to every prime and state.")
    put(.049,.694,"Which conjugate is larger?",13.2,INK,True)
    put(.049,.642,"Difference in weights, across 48 new products",10.6,QUIET)
    ax = fig.add_axes([.094,.318,.338,.27])
    for p in (-1,1):
        ax.plot([-4,4],[-4*p,4*p],color=LINE,lw=1.35)
    ax.axhline(0,c=LINE,lw=.8)
    ax.axvline(0,c=LINE,lw=.8)
    for j,col in enumerate((BRICK,TEAL)):
        a,b = [],[]
        for ref,z in zip(g["refs"]["fresh"],obs,strict=True):
            frame = z["bob"][1]
            vals = frame["corrected"][0] if j else frame["raw"]
            for k,(u,c,r) in enumerate(vals):
                if c:
                    a.append(sum(ref["gaps"][k%4])/2e12)
                    b.append(u/1e12)
        ax.scatter(a,b,s=8,color=col,alpha=.76,edgecolor="none",zorder=3)
    ax.set(xlim=(-4.1,4.1),ylim=(-4.1,4.1),xticks=[-4,-2,0,2,4],yticks=[-4,-2,0,2,4])
    ax.set_xlabel("Independent difference",labelpad=7)
    ax.set_ylabel("Reader estimate",labelpad=7)
    ax.text(-3.96,1.18,"Reversed",color=BRICK,fontsize=9.8,weight="bold")
    ax.text(1.12,3.65,"Aligned",color=TEAL,fontsize=9.8,weight="bold",ha="center")
    put(.493,.694,"When can it give a safe answer?",13.2,INK,True)
    put(.493,.642,"Correct calls out of 48, including all noise up to 9.5 ppm",10.3,QUIET)
    put(.617,.57,"Height .05",10.6,BLUE,True)
    put(.809,.57,"Height 1",10.6,TEAL,True)
    for i,label in enumerate(("2 + i","3 + 2i","4 + i","5 + 2i")):
        y = .507-.076*i
        put(.493,y,label,11,INK,True)
        for j,x in enumerate((.617,.809)):
            k = scores[i+4*j]["robust"]["correct"]
            col = (BLUE,TEAL)[j]
            ax = fig.add_axes([x,y-.009,.102,.018])
            ax.barh(0,48,color=LINE,height=1)
            ax.barh(0,k,color=col,height=1)
            ax.set(xlim=(0,48),ylim=(-.5,.5))
            ax.set_axis_off()
            put(x+.14,y,str(k),11,col,True,ha="right")
    put(.493,.237,"A symmetric reference gave no orientation in either frame.",10.1,QUIET)
    put(.049,.136,"CONTROL",9.8,BRICK,True)
    put(.150,.136,"On clean data, all 305 issued signs were wrong under reversal. One bit corrected all 305. The reader withheld 79.",10.3)
    put(.049,.083,"LIMIT",9.8,BLUE,True)
    put(.150,.083,"At height .05, even a gap of 4 at 5 + 2i can look like a tie. Alignment cannot guarantee a decision there.",10.3)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for name,plot in (("PAIRS233.png",pairs),("ANCHOR233.png",anchor)):
        save(name,plot(),write)
