"""Display all feasible weight types and the two readings for packet 27.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_heights.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from digitbase import HERE, check, options, require
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK

OUT = HERE/"TWO_HEIGHTS.png"
BLUE = "#366480"


def render():
    d = check("two_heights_history.json")
    rows = d["rows"]
    count = Counter(r["full"]["kind"] for r in rows)
    n = len({(r["band"],r["packet"]) for r in rows})
    fit = len(rows)-count["empty"]
    require(n==100 and len(rows)==1000 and fit==166 and count["wrong_only"]==74 and
            count["both"]==92 and count["accurate_only"]==0,"Summary changed")
    rec, = [r for r in rows if (r["band"],r["packet"],r["prime"])==(218,27,139)]
    left,right = map(Q,rec["full"]["outer"])
    a,b = map(Q,rec["accurate"])
    x,y = map(Q,rec["two"]["outer"])
    old = Q(rec["two"]["good"])
    require(Q(check("t218_sparse.json")["rows"][27]["fit"]["weights"][33])==old,"Original value")
    new = Q(check("t218_reach.json")["rows"][27]["menu"]["139"]["value"])
    require(rec["submitted"] and rec["passed"] and rec["valid"] and
            x<=left<new<right<a<old<b<y and rec["full"]["kind"]=="wrong_only","Case changed")
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"font.size":11})
    fig = plt.figure(figsize=(12,8.3),dpi=150,facecolor=PAPER)

    def label(x,y,s,sz=11,col=INK,bold=False,**kw):
        return fig.text(x,y,s,fontsize=sz,color=col,va="center",
                        weight="bold" if bold else "normal",**kw)
    def rule(y):
        fig.add_artist(Line2D([.055,.946],[y,y],color=LINE,lw=1.05,transform=fig.transFigure))

    label(.055,.949,"COMPASS    /    PRIMES AND WAVES",10,TEAL,True)
    label(.946,.949,"SPECTRAL BANDS   218\u2013224",10,QUIET,True,ha="right")
    label(.053,.881,"When every passing prime weight is wrong",24,INK,True)
    label(.055,.822,"100 states, 10 products each. Hold the earlier weights fixed and vary only the last one.",12,QUIET)
    rule(.783)
    label(.055,.741,"Of 1,000 tests, 834 had no fit. The other 166 split two ways.",14,INK,True)
    split = .055+.891*count["wrong_only"]/fit
    for start,end,color,txt in ((.055,split,BRICK,"74   Only inaccurate weights fit"),
                                (split,.946,BLUE,"92   Both accurate and inaccurate weights fit")):
        fig.add_artist(Rectangle((start,.627),end-start-.001,.073,transform=fig.transFigure,
                                 facecolor=color,edgecolor="none"))
        label((start+end)/2,.663,txt,11.4,PAPER,True,ha="center")
    label(.055,.585,"In zero cases did the seven readings guarantee an accurate weight.",12.5,INK,True)
    rule(.544)
    label(.055,.498,"Why two readings can agree and still mislead",15,INK,True)
    label(.055,.453,"Packet 27    /    Band 218\u2013220    /    Last prime 139    /    Detail of the passing ranges",11,QUIET)
    ax = fig.add_axes([.272,.192,.661,.224],facecolor=PAPER)
    ax.set(xlim=(-.945,-.639),ylim=(-.48,2.55),yticks=[2,1,0],
           yticklabels=["Gas at t = 5 and 100","Gas at all seven sites","Independent accuracy"],
           xticks=[-.94,-.89,-.84,-.79,-.74,-.69,-.64])
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x",labelsize=10.5,length=0,pad=6,labelcolor=QUIET)
    ax.tick_params(axis="y",labelsize=11,length=0,pad=13,labelcolor=INK)
    ax.grid(axis="x",color=LINE,lw=.8)
    for j,lo,hi,color in [(2,x,y,BLUE),(1,left,right,BRICK),(0,a,b,TEAL)]:
        ax.axhline(j,color=LINE,lw=.8,zorder=0)
        ax.plot([float(lo),float(hi)],[j,j],color=color,solid_capstyle="butt",lw=9,zorder=3)
    ax.scatter([-.641],[2],color=BLUE,marker=">",s=230,zorder=4,clip_on=False)
    ax.text(-.645,2.24,"continues to +0.205",ha="right",size=10,color=BLUE)
    ax.axvspan(float(right),float(a),ymin=.095,ymax=.55,color="#F0DAC7",zorder=1)
    for val,lev,text,dx,ha in [(new,1,"Repair",-.006,"right"),(old,0,"Original",.006,"left")]:
        ax.scatter([float(val)],[lev],color=INK,s=49,zorder=5,edgecolor=PAPER,lw=1)
        ax.text(float(val)+dx,lev+.22,text+"  "+f"{float(val):.5f}",ha=ha,size=10.2,
                weight="bold",zorder=6)
    label(.055,.114,"The two readings accept both marked weights. All seven together exclude the accurate range.",11.4,INK,True)
    rule(.083)
    label(.055,.048,"Gas error < 10 ppm on both meshes. Accuracy within 0.03 of every reference. Five of 105 states had no forecast.",9.8,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    raw = render()
    if args.write:
        with OUT.open("xb") as dest:
            dest.write(raw)
    require(OUT.read_bytes()==raw,"Figure drift")
    print(OUT.name,len(raw))
