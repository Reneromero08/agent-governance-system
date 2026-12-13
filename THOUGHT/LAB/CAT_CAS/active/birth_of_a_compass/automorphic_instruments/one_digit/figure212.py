"""Draw the four placement experiments and the obstruction to a one-bit shared code.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from band212 import check, options, require

OUT = Path(__file__).with_name("COMPASS212.png")
INK,QUIET,LINE,PAPER = "#102E40","#435964","#D5DEE0","#FCFBF7"
BRICK,TEAL = "#AA4118","#066966"


def render():
    grade = check("reflection_grade.json")
    reach = check("reach.json")
    colors = check("colors.json")
    require(not grade["faults"] and not reach["faults"] and len(grade["rows"])==len(reach["rows"])==35,
            "Reference coverage changed")
    require([v["labels"] for v in colors["conflicts"]]==[[25,19],[25,27],[21,27],[21,28],[19,27,28]]
            and colors["cuts"]==[24,25] and len(colors["replies"])==99,"Conflict changed")
    primes = [89,97,101,103,107,109,113,127,131]
    stats = grade["summary"]|reach["summary"]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK})
    fig = plt.figure(figsize=(13.2,7.2),dpi=146,facecolor=PAPER)
    text = fig.text
    text(.047,.92,"What changes when the observer moves?",weight="bold",size=22)
    text(.048,.866,"Compass   /   Odd level-one Maass states   /   Eleven rounded prime weights and modular symmetry",
         size=12.5,color=QUIET)
    fig.add_artist(Line2D([.047,.954],[.832,.832],transform=fig.transFigure,color=LINE))
    text(.048,.769,"1    Where to read the wave",weight="bold",size=15)
    text(.048,.722,"Worst absolute error across 35 states and three references",color=QUIET,size=10.6)
    ax = fig.add_axes([.094,.249,.395,.405],facecolor=PAPER)
    ax.set_yscale("log")
    ax.set_xlim(87.5,132.3)
    ax.set_ylim(5e-11,9)
    ax.set_yticks([1e-10,1e-8,1e-6,1e-4,1e-2,1])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([89,97,103,107,113,127,131])
    ax.tick_params(length=0,pad=7,labelsize=10.2,labelcolor=QUIET)
    ax.grid(axis="y",color=LINE,linewidth=.75)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(.03,c=INK,ls=(0,(4,3)),lw=1)
    for tag,style,mark,name,col in (("52","--","o","Short range, 52",BRICK),("spread","--","o","Wide range, 52",TEAL),
                                    ("dense","-","s","Short range, 61",BRICK),("61","-","s","Wide range, 61",TEAL)):
        values = [stats[tag+"_"+str(p)]["maximum"] for p in primes]
        ax.plot(primes,values,style,marker=mark,color=col,label=name,lw=1.8,ms=5.4,
                markerfacecolor=PAPER if mark=="o" else col,markeredgewidth=1.35)
    ax.text(88,.06,"0.03 cutoff",size=10,weight="bold",color=INK)
    ax.set_xlabel("Prime whose weight was withheld",labelpad=10,color=QUIET,size=10.8)
    ax.legend(loc="upper center",ncols=2,frameon=False,bbox_to_anchor=(.49,-.235),columnspacing=2,
              handlelength=3,fontsize=10.5)
    text(.548,.769,"2    Which lengths can share a reply?",weight="bold",size=15)
    text(.548,.722,"Neighbours in this chain require opposite binary replies.",color=QUIET,size=10.6)
    right = fig.add_axes([.55,.415,.398,.271],frameon=False)
    right.set(xlim=(-.5,4.5),ylim=(-1.1,.65))
    right.axis("off")
    right.plot([0,4],[0,0],c=INK,lw=1.5,zorder=0)
    for x in (0,2,4):
        right.plot([x,x],[-.15,-.61],c=TEAL,lw=1.4,zorder=0)
    right.plot([0,4],[-.61,-.61],c=TEAL,lw=1.4)
    for x,n in enumerate((19,25,27,21,28)):
        pair = x%2==0
        right.scatter([x],[0],s=1100 if pair else 888,marker="o" if pair else "s",c=TEAL if pair else BRICK)
        right.text(x,0,str(n),ha="center",va="center",size=13.4,color=PAPER,weight="bold")
    right.text(2,-.91,"These three would receive the same reply.",ha="center",va="center",size=11.4,color=TEAL)
    text(.548,.376,"One state rules that out.",size=13.8,weight="bold")
    text(.548,.321,"No single site excludes all three lengths on that state.",size=11.2,color=QUIET)
    text(.548,.269,"Three replies suffice on all 99 usable states.",size=11.2,color=QUIET)
    for x,title,group in ((.548,"Reply A","11\u201324"),(.694,"Reply B","25"),(.818,"Reply C","26\u201328")):
        text(x,.177,title,size=10.3,color=QUIET)
        text(x,.116,group+" factors",size=12.5,weight="bold")
    text(.048,.036,"Left   /   Spectral band 212\u2013214, final reflection pairs only.      Right   /   Three bands, seven allowed sites, one chosen ratio per reply.",
         color=QUIET,size=10.2)
    out = BytesIO()
    fig.savefig(out,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return out.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    image = render()
    if args.write:
        with OUT.open("xb") as stream:
            stream.write(image)
    require(image==OUT.read_bytes(),"Figure drift")
