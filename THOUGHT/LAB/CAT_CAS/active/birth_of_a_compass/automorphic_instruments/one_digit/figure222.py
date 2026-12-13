"""Compare the error needed to keep the paired estimates with the largest error that preserves precision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from io import BytesIO
from math import ceil, floor, log10
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator

from band222 import prior, options, require, route
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK

OUT = Path(__file__).with_name("BAND222.png")


def render():
    cases = prior.check("cutoff.json")["rows"]
    votes = prior.check("observer.json")["summary"]
    require(all(r["in_box"] and r["critical"] is not None for r in cases),"Need box and finite crossing")
    points = [(float(Q(r["start"]))*1e6,float(min(Q(r["critical"]),Q(r["rival"])))*1e6,r["viable"])
              for r in cases]
    n = len(points)
    high = sum(y>x for x,y,_ in points)
    require(high==votes["adaptive"]["joint"] and all((y>x)==z and min(x,y)>0 for x,y,z in points),
            "Log-scale values or ties require relabeling")
    fig = plt.figure(figsize=(12.4,7.7),dpi=140,facecolor=PAPER)
    def title(x,y,s,size=11,ink=QUIET,bold=False):
        fig.text(x,y,s,ha="left",va="center",color=ink,fontsize=size,weight="bold" if bold else "normal")
    title(.054,.932,"When can a cutoff identify the weight at 41?",22,INK,True)
    title(.054,.870,f"Band 222\u2013224    /    {n} supplied locations    /    Free weights at 37 and 41    /    Required precision \u00b10.03")
    title(.054,.782,"A   Two demands on the same cutoff",14,INK,True)
    title(.054,.733,f"\u25cf  Compatible on {high} states",10.7,TEAL,True)
    title(.285,.733,f"\u25b2  Incompatible on {n-high}",10.7,BRICK,True)
    a = fig.add_axes([.112,.220,.359,.457],facecolor=PAPER)
    low = floor(log10(min(min(x,y) for x,y,_ in points)))
    top = ceil(log10(max(max(x,y) for x,y,_ in points)))
    ticks = [10.**j for j in range(low,top+1)]
    for axis in (a.xaxis,a.yaxis):
        axis.set_ticks_position("none")
    a.set_xscale("log")
    a.set_yscale("log")
    for axis in (a.xaxis,a.yaxis):
        axis.set_ticks(ticks,labels=[f"{t:g}" for t in ticks])
        axis.set_minor_locator(NullLocator())
    span = ticks[0]*.82,ticks[-1]*1.17
    a.set(xlim=span,ylim=span)
    a.spines[:].set_visible(False)
    a.tick_params(axis="both",length=0,pad=6,labelsize=10,labelcolor=QUIET)
    a.grid(color=LINE,lw=.8)
    a.plot(span,span,ls=(0,(4,3)),lw=1.1,c=INK,zorder=2)
    for k,color,mark in ((True,TEAL,"o"),(False,BRICK,"^")):
        xy = [(x,y) for x,y,z in points if z==k]
        if xy:
            a.scatter(*zip(*xy),s=43,c=color,marker=mark,linewidths=.7,edgecolors=PAPER,zorder=3,alpha=.92)
    a.set_xlabel("Error needed to keep both reference pairs",labelpad=9,color=INK,fontsize=10.5)
    a.set_ylabel("Largest error allowed by precision and rivals",labelpad=8,color=INK,fontsize=10.5)
    title(.539,.782,"B   How often each cutoff worked",14,INK,True)
    title(.539,.730,"The reader saw a location and 11 rounded weights.",10.4)
    title(.539,.694,"Only the grader saw the hidden reference pairs.",10.4)
    title(.540,.621,"\u25a0  Joint pass",10.5,TEAL,True)
    title(.689,.621,"\u25a0  A reference pair failed",10.5,BRICK,True)
    for j,(key,label) in enumerate((("fixed","Original cutoff"),("trained","Best historical constant"),
                                    ("adaptive","Per-state cutoff"))):
        y = .548-j*.134
        v = votes[key]
        title(.54,y,label,11.5,INK,True)
        title(.846,y,f"{v['joint']} / {n} pass",10.5,TEAL,True)
        ax = fig.add_axes([.54,y-.069,.397,.038])
        ax.set(xlim=(0,n),ylim=(0,1))
        ax.set_axis_off()
        for count,color in ((n,"#DBDFDA"),(v["emit"],BRICK),(v["joint"],TEAL)):
            if count:
                ax.barh(.5,count,height=.92,color=color)
    title(.54,.164,"Every rule returned a narrow range on all 36 states.",10.4)
    title(.054,.070,"In A, both axes show maximum residuals in millionths on log scales. Each point above the diagonal has a usable cutoff.",10.1)
    title(.054,.034,"A joint pass keeps both reference pairs, rejects both rivals 0.0001 away and leaves a range of at most 0.06 at prime 41.",10.1)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    with route():
        data = render()
    if args.write:
        with OUT.open("xb") as stream:
            stream.write(data)
    require(OUT.read_bytes()==data,"Figure drift")
