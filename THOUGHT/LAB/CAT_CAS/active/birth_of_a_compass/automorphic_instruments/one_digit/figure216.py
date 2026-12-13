"""Compare the price of a successful product with witnesses under restricted observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from band216 import check, options, require
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK
from grade_shift212 import product
from shift212 import P

OUT = Path(__file__).with_name("BAND216.png")


def render():
    packet = 32
    gap = check("gap.json")["rows"][packet]
    witness = check("cross.json")
    pivot = check("pivot.json")
    moved = check("moved.json")["report"]["primary"]["rows"][packet]
    require(gap["interval"]=="fail" and not moved["only"] and moved["before"] and
            all(not v["contrary"] for v in pivot["counts"].values()),"Changed result")
    fit = check("sparse.json")["rows"][packet]["fit"]["weights"]
    replacement = check("move.json")["rows"][packet]["fit"]["weights"]
    p = P.index(163)
    ref = float(Q(gap["gap"]["hull"][1]))
    meshes, = [v["ratios"] for v in check("direct.json")["forms"] if v["index"]==gap["index"]]
    t = np.array([[complex(float(x),float(y)) for x,y in m] for m in meshes])
    def error(x):
        y = np.array([complex(*a) for a in product(fit[:p]+[x])])
        return 1e6*abs(y/t-1).max()
    x = np.linspace(.20,.36,225)
    y = [error(z) for z in x]
    require(abs(error(fit[p])-moved["error"]["old"]*1e6)<1e-7 and
            abs(error(replacement[p])-moved["error"]["only"]*1e6)<1e-7,"Point drift")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK})
    fig = plt.figure(figsize=(14.2,7.35),facecolor=PAPER,dpi=128)
    def text(x,y,s,**kw):
        fig.text(x,y,s,**({"size":11,"color":INK}|kw))
    text(.044,.921,"When a more accurate prime weight spoils a gas prediction",size=23,weight="bold")
    text(.045,.865,"Packet 32     /     odd Maass states, 216 to 218     /     prime cutoff 163     /     lower gas error is better",color=QUIET)
    text(.045,.777,"A    Change only the last weight",weight="bold",size=14)
    text(.045,.733,"Earlier weights held at the original estimates.",color=QUIET)
    text(.534,.777,"B    Change what the observer knows",weight="bold",size=14)
    text(.534,.733,"Allow all weights to vary inside the stress intervals.",color=QUIET)
    a = fig.add_axes([.094,.235,.372,.44],facecolor=PAPER)
    a.axvspan(ref-.03,ref+.03,color="#e6ebe8")
    a.axhline(10,lw=1.35,color=TEAL,ls="--")
    a.plot(x,y,color=INK,lw=2.5)
    a.set_ylim(9.65,10.7)
    a.set_xlim(.2,.36)
    a.set_yticks([9.8,10,10.2,10.4,10.6])
    a.set_xticks([.20,.24,.28,.32,.36])
    a.set_xlabel("Weight at prime 163",labelpad=9,color=INK)
    a.set_ylabel("Worst gas error (ppm)",labelpad=8,color=INK)
    a.text(ref,10.635,"Allowed \u00b10.03",ha="center",fontsize=10,color=QUIET)
    a.text(.204,9.936,"Pass below 10",color=TEAL,fontsize=10)
    for xx,tag,off,ha in [(fit[p],"Original",(0,-22),"center"),(replacement[p],"Replacement",(7,14),"left"),
                           (ref,"Reference",(7,13),"left")]:
        yy = error(xx)
        a.scatter([xx],[yy],s=62,marker="o" if yy<10 else "s",color=TEAL if yy<10 else BRICK,zorder=4)
        a.annotate(tag,(xx,yy),xytext=off,textcoords="offset points",ha=ha,fontsize=10,color=INK)
    b = fig.add_axes([.567,.235,.386,.44],facecolor=PAPER)
    b.set_xlim(9.80,10.52)
    b.set_xticks([9.8,10,10.2,10.4])
    b.set_ylim(-.15,3.44)
    b.set_yticks([])
    b.axvline(10,lw=1.35,ls="--",color=TEAL)
    b.set_xlabel("Worst gas error (ppm)",labelpad=9,color=INK)
    for j,label in enumerate(["Other ten readings, fixed targets","Only prime 2, fixed targets","All eleven, wider targets"]):
        height = 2.52-j*1.14
        b.text(9.806,height+.39,label,color=INK,fontsize=10.6,weight="bold",
               bbox=dict(facecolor=PAPER,edgecolor="none",pad=1))
        if j==1:
            l,u = witness["exclusion"]["163"]["ppm"]
            b.plot([l,u],[height,height],lw=6,color=BRICK,solid_capstyle="butt")
            b.text((l+u)/2,height-.27,"Entire enclosure above 10",ha="center",size=10,color=BRICK)
        else:
            tag = "ten" if j==0 else "eleven"
            for v in witness["witnesses"][tag][:2]:
                e = v["products"]["163"]["ppm"][1]
                b.scatter([e],[height],marker="o" if e<10 else "s",s=62,color=TEAL if e<10 else BRICK,zorder=4)
                b.text(e-.014 if e<10 else e+.014,height,f"{e:.4f}",ha="right" if e<10 else "left",
                       va="center",size=10.5)
    for axis,grid in ((a,"y"),(b,"x")):
        axis.set_axisbelow(True)
        axis.grid(axis=grid,color=LINE,lw=.7)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0,pad=7,labelsize=10,labelcolor=INK)
    text(.045,.077,"A    The passing weight missed the reference by 0.0680.",color=QUIET,size=10.5)
    text(.535,.077,"B    Points are examples. The bar bounds all allowed inputs.",color=QUIET,size=10.5)
    text(.045,.034,"The two panels use different constraints. The uncertainty boxes may include vectors that no Maass state realizes.",color=QUIET,size=10)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    image = render()
    if args.write:
        with OUT.open("xb") as stream:
            stream.write(image)
    require(image==OUT.read_bytes(),"Figure drift")
