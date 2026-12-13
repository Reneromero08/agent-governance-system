"""Plot final-site errors and the two choices where the allocation of uncertainty matters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from io import BytesIO

from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from band214 import check, options, require
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK

OUT = Path(__file__).with_name("BAND214.png")


def render():
    src = check("results.json")["report"]["registered"]
    points = [x for x in src["rows"] if not x["abstained"]]
    budget = check("diagnostic.json")["report"]["registered"]["rows"]
    discs = check("disc.json")["rows"]
    observations = check("sparse.json")["rows"]
    require(len(points)==33 and src["summary"]["abstentions"]==[24],"Population")
    fig = plt.figure(figsize=(13.8,6.8),facecolor=PAPER,dpi=128)
    def text(x,y,s,**kw):
        fig.text(x,y,s,**({"color":INK,"size":11}|kw))
    text(.048,.928,"When a prime product repairs a sparse wave",size=23,weight="bold")
    text(.048,.872,"Odd Maass states    /    214 to 216    /    33 original forecasts, 1 abstention    /    relative error in parts per million (ppm)",color=QUIET)
    text(.048,.776,"A    Reconstructing the reading at t = 100",size=14,weight="bold")
    text(.558,.776,"B    Two products near the 10 ppm limit",size=14,weight="bold")
    text(.048,.730,"Ranges across 33 states, using the worse of two grids.",size=10.5,color=QUIET)
    text(.558,.730,"Bars bound the worst error across seven readings.",size=10.5,color=QUIET)
    ax = fig.add_axes([.165,.205,.346,.46],facecolor=PAPER)
    keys = ["reverse","raw","unit","short","budget","primary"]
    labels = ["Wrong sign","Uncorrected","Unit ratio","Through 31","Adaptive cutoff","Through 157"]
    ax.set_xscale("log")
    ax.set_xlim(.0001,1000)
    ax.set_ylim(-.57,5.7)
    ax.set_yticks(range(6),labels[::-1])
    ax.set_xticks([.0001,.001,.01,.1,1,10,100,1000],[".0001",".001",".01",".1","1","10","100","1,000"])
    ax.set_xticks([],minor=True)
    ax.axvline(.25,ymax=.938,color=INK,lw=1.25,ls="--")
    ax.text(.25,5.55,"0.25 ppm",ha="center",va="bottom",color=INK,size=10)
    for j,key in enumerate(keys):
        y = 5-j
        def value(r):
            if key=="budget":
                item = budget[r["packet"]]
                return item["scores"][str(item["chosen"])]["wave"]
            return r["gas"][key]["errors"][-1]
        xs = sorted(1e6*value(r) for r in points)
        require(min(xs)>.0001 and max(xs)<1000,"Log axis range")
        col = TEAL if max(xs)<.25 else BRICK
        ax.plot([min(xs),max(xs)],[y,y],lw=5,color=col,solid_capstyle="round")
        ax.scatter(median(xs),y,marker="|",color=INK,s=145,lw=1.8,zorder=4)
        label = f"{max(xs):.4g}"
        right = key in ("unit","primary","budget")
        ax.annotate(label,xy=(max(xs) if right else min(xs),y),xytext=(7 if right else -7,0),
                    ha="left" if right else "right",va="center",color=INK,fontsize=10.5,
                    textcoords="offset points",bbox=dict(facecolor=PAPER,edgecolor="none",pad=1))
    text(.338,.102,"Final-site error (ppm, logarithmic scale)",color=QUIET,ha="center",size=10.5)
    bx = fig.add_axes([.659,.205,.299,.46],facecolor=PAPER)
    bx.axvline(10,ymax=.938,color=INK,lw=1.25,ls="--")
    bx.text(10,5.55,"10 ppm",ha="center",va="bottom",color=INK,size=10)
    bx.set_xlim(9.46,10.46)
    bx.set_ylim(-.57,5.7)
    bx.set_yticks([4.55,3.63,1.55,.63],["Uniform","By site","Uniform","By site"])
    bx.set_xticks([9.5,9.75,10,10.25,10.4],["9.5","9.75","10","10.25","10.4"])
    for i,base in ((8,4.55),(33,1.55)):
        v,d = observations[i],discs[i]
        cut = str(d["choice"])
        g = [abs(complex(*p)/complex(*w)-1) for p,w in zip(v["products"][cut],v["forecasts"]["primary"],strict=True)]
        b = [float(Q(x)) for x in d["radii"]]
        e = .25e-6
        uniform = ((1-e)*max(g)-e,(1+e)*max(g)+e)
        site = (max((x-y)/(1+y) for x,y in zip(g,b)),max((x+y)/(1-y) for x,y in zip(g,b)))
        point = src["rows"][i]["products"][cut]["maximum"]*1e6
        bx.text(9.47,base+.63,f"Packet {i}   /   cutoff {cut}",size=10,color=INK,weight="bold")
        for delta,(left,right),col in ((0,uniform,QUIET),(.92,site,BRICK if point>=10 else TEAL)):
            y = base-delta
            require(left*1e6<=point<=right*1e6,"Outside assumed error")
            bx.plot([left*1e6,right*1e6],[y,y],color=col,lw=4,solid_capstyle="round")
            bx.scatter(point,y,marker="D",color=INK,s=39,zorder=5)
        bx.text(9.5 if point>10 else 10.37,base-.92,f"{point:.3f} ppm",ha="left" if point>10 else "right",
                va="center",color=INK,size=10.5,bbox=dict(facecolor=PAPER,edgecolor="none",pad=1))
    text(.809,.102,"Worst product error (ppm)",color=QUIET,ha="center",size=10.5)
    for axis in (ax,bx):
        axis.set_axisbelow(True)
        axis.grid(axis="x",color=LINE,lw=.7)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0,labelcolor=INK,labelsize=10,pad=7)
    text(.048,.036,"Vertical ticks mark medians. Labels show maximum errors.",size=9.9,color=QUIET)
    text(.635,.036,"Diamonds show the independent numerical check.",size=9.9,color=QUIET)
    image = BytesIO()
    fig.savefig(image,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return image.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    image = render()
    if args.write:
        with OUT.open("xb") as stream:
            stream.write(image)
    require(image==OUT.read_bytes(),"Figure drift")
