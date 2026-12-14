"""Show the exact gas resolution threshold and a pair invisible at every frequency.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from fractions import Fraction as Q
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

from digitbase import HERE, check, require, options
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK

OUT = HERE/"RESOLUTION224.png"


def threshold(p,h):
    w = p**(-2.5)/(1+p**(-5.0))
    return 2e6*h*w/(1+(h*w)**2)


def display():
    d = check("resolution224.json")
    data = [r for r in d["rows"] if r["prime"]>=19]
    for r in data:
        p = r["prime"]
        require(abs(1e6*float(Q(r["squared"]))**.5-threshold(p,.03))<1e-10,"Threshold mismatch")
    require([r["prime"] for r in data if r["resolvable"]]==[19,23,29,31],"Threshold changed")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,"axes.labelcolor":QUIET,
                         "xtick.color":QUIET,"ytick.color":QUIET,"axes.facecolor":PAPER})
    fig = plt.figure(figsize=(13,7.8),dpi=158,facecolor=PAPER)

    def note(x,y,s,size=11,col=INK,bold=False,**kwargs):
        fig.text(x,y,s,fontsize=size,color=col,va="center",weight="bold" if bold else "normal",**kwargs)

    def line(y):
        fig.add_artist(Line2D([.048,.952],[y,y],color=LINE,lw=1,transform=fig.transFigure))

    note(.048,.947,"COMPASS    /    PRIMES AND WAVES",10,TEAL,True)
    note(.952,.947,"ONE UNKNOWN WEIGHT    /    ALL OTHER FACTORS KNOWN",9.5,QUIET,True,ha="right")
    note(.047,.875,"What can a 10 ppm gas reading tell us?",26,INK,True)
    note(.048,.812,"A guarantee of \u00b10.03 ends at prime 31. From 37 on, two different weights can pass at every frequency.",12.6)
    line(.767)
    note(.048,.712,"Precision needed to guarantee \u00b10.03",14.3,INK,True)
    note(.048,.666,"Largest allowed relative error, in parts per million",10.6,QUIET)
    note(.545,.712,"One answer fits both \u22120.04 and +0.04",14.3,INK,True)
    note(.545,.666,"Error of either prediction against their common midpoint",10.6,QUIET)
    a,b = [fig.add_axes([x,.298,.37,.304]) for x in (.091,.579)]
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color=LINE,linewidth=.9,zorder=0)
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.axhline(10,color=INK,linestyle=(0,(4,3)),linewidth=1.25,zorder=2)
        ax.tick_params(which="minor",length=0)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set(xlim=(17,195),ylim=(.1,50),xlabel="Prime whose weight is hidden")
    a.xaxis.labelpad=10
    a.set_xticks([19,31,37,61,101,157],labels=["19","31","37","61","101","157"])
    a.set_yticks([.1,1,10,40],labels=["0.1","1","10","40"])
    a.yaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_locator(NullLocator())
    curve = np.geomspace(19.,179.,500)
    a.plot(curve,threshold(curve,.03),lw=1.35,color=QUIET,zorder=2)
    for r in data:
        p = r["prime"]
        a.scatter(p,threshold(p,.03),s=60 if p in (31,37) else 22,edgecolor=PAPER,
                  color=TEAL if r["resolvable"] else BRICK,zorder=4)
    for p,offset,align in ((31,(2,18),"left"),(37,(3,-21),"right"),(139,(-74,-3),"right")):
        a.annotate(("139    " if p==139 else "")+f"{threshold(p,.03):.3g} ppm",(p,threshold(p,.03)),xytext=offset,
                   arrowprops=dict(arrowstyle="-",lw=.9,color=BRICK,shrinkB=4) if p==139 else None,
                   textcoords="offset points",ha=align,color=TEAL if p==31 else BRICK,fontsize=10.3,weight="bold")
    a.text(187,12.8,"10 ppm",ha="right",size=10,color=INK)
    b.set(xlim=(0,1.95),ylim=(0,16),xlabel="Imaginary part of s  (real part fixed at 2.5)")
    b.xaxis.labelpad=10
    b.set_xticks([0,.5,1,1.5],labels=["0","0.5","1","1.5"])
    b.set_yticks([0,5,10,15])
    for p,col in ((31,TEAL),(37,BRICK)):
        u = p**-2.5
        t0 = np.pi/np.log(p)
        t = np.sort(np.append(np.linspace(0,1.95,900),t0))
        v = p**(-2.5-1j*t)
        def response(x):
            return (1-x*u+u*u)/(1-x*v+v*v)
        f,g = response(-.04),response(.04)
        error = 1e6*np.abs((f-g)/(f+g))
        peak = threshold(p,.04)
        require(abs(peak-max(error))<1e-7 and (peak<10)==(p==37),"Midpoint")
        b.plot(t,error,lw=2.5,color=col,zorder=4)
        b.scatter(t0,peak,s=48,ec=PAPER,color=col,zorder=5)
        b.annotate(f"Prime {p}   {peak:.2f} ppm",(t0,peak),xytext=(0,8 if p==31 else -31),ha="center",
                   textcoords="offset points",fontsize=10,weight="bold",color=col)
    b.text(1.94,10.8,"10 ppm",ha="right",size=10,color=INK)
    line(.166)
    note(.048,.115,"At 139 the guarantee would require 0.263 ppm, even with every other weight given.",13,INK,True)
    note(.048,.061,"This bound allows a free Euler coefficient. Modular symmetry can rule out alternatives that gas readings alone permit.",10.65,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    data = display()
    if args.write:
        with OUT.open("xb") as dest:
            dest.write(data)
    require(data==OUT.read_bytes(),"Image drift")
    print(OUT.name,len(data))
