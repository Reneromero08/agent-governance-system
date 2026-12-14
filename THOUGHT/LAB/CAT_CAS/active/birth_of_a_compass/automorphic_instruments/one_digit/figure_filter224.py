"""Show the common log-magnitude error budget and the one-phase design sweep.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_filter224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 compare representation choices under a fixed tolerance
BRANCH_STATUS: OPEN
OFF_MOONSHOT: design bounds and finite synthetic examples
OFF-FRAME: projects a log-magnitude curve onto prime frequencies
"""
from fractions import Fraction as Q
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from digitbase import HERE, check, options, require
from figure_shift212 import PAPER, INK, TEAL, QUIET, LINE, BRICK

BLUE = "#315595"
AMBER = "#DB8943"
SKY = "#9DBDBA"


def sheet(tag,title,sub):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":INK,"axes.labelcolor":QUIET,
                         "xtick.color":QUIET,"ytick.color":QUIET,"axes.facecolor":PAPER,
                         "axes.spines.left":False,"axes.spines.bottom":False,"axes.spines.right":False,
                         "axes.spines.top":False,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(12.5,7.4),dpi=144,facecolor=PAPER)
    def put(x,y,t,size=11,c=INK,b=False,**kw):
        fig.text(x,y,t,size=size,color=c,weight="bold" if b else "normal",va="center",**kw)
    def rule(y):
        fig.add_artist(Line2D([.049,.951],[y,y],color=LINE,lw=1,transform=fig.transFigure))
    put(.049,.946,"COMPASS     /     PRIMES AND WAVES",10,TEAL,True)
    put(.951,.946,tag,9.8,QUIET,True,ha="right")
    put(.047,.872,title,24,INK,True)
    put(.049,.804,sub,11.8)
    rule(.753)
    rule(.194)
    return fig,put


def log_grid():
    d = check("verify_filter224.json")
    data = check("filter224.json")
    ps = data["primes"]
    require(ps==[r["prime"] for r in d["rows"]] and d["best"]==data["design"],"Prime order")
    require(d["best"]["prime"]==127 and d["best"]["queries"]==31678 and all(data["tests"].values()),
            "Simulation changed")
    fig,put = sheet("SHARED READINGS     /     REAL PART  1.4",
                     "One set of readings separates all 38 prime weights",
                     "The simulation supplies 31,678 log magnitudes per state. Each prime through 163 uses that same set.")
    a = fig.add_axes([.105,.304,.838,.376])
    xx = np.arange(len(ps))
    a.set_axisbelow(True)
    a.grid(axis="y",color=LINE,lw=.8)
    error = np.array([[float(Q(r[k])) for r in d["rows"]] for k in ("noise","aliases","near","remote")])
    worst = np.max([[float(x) for x in row["errors"]] for k,v in data["rows"].items()
                    if k!="short" for row in v],axis=0)
    require(np.all(worst<=error.sum(axis=0)) and max(error.sum(axis=0))<.03,"Bound failed")
    a.bar(xx,error[0],.79,color=SKY,label="Reading error")
    a.bar(xx,error[1]+error[3],.79,bottom=error[0],color=BLUE,label="Distant frequencies")
    a.bar(xx,error[2],.79,bottom=error[0]+error[1]+error[3],color=AMBER,label="Nearby prime powers")
    a.scatter(xx,worst,s=20,c=INK,linewidths=.5,edgecolors=PAPER,label="Worst simulated error",zorder=4)
    a.axhline(.03,color=BRICK,lw=1.25,ls=(0,(4,3)))
    a.text(-.83,.0309,"Required accuracy    0.03",size=10,color=BRICK,weight="bold")
    j = ps.index(127)
    a.annotate("127 sits next to 128 = 2\u2077",xy=(j,.027),xytext=(j-13,.0256),
               arrowprops=dict(arrowstyle="-",lw=1.1,color=BRICK,shrinkB=7),color=BRICK,size=10.6,weight="bold")
    a.set(xlim=(-1,len(ps)),ylim=(-.0012,.034),yticks=[0,.01,.02,.03],yticklabels=["0",".01",".02",".03"],
          ylabel="Absolute error in the weight",xlabel="Target prime")
    a.tick_params(pad=7)
    a.xaxis.labelpad=8
    a.yaxis.labelpad=9
    shown = [2,11,23,37,53,71,89,107,127,139,151,163]
    a.set_xticks([ps.index(p) for p in shown],labels=list(map(str,shown)))
    a.legend(loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.49,1.01),fontsize=10.4)
    put(.049,.145,"Largest error bound    .02984 at prime 127",12.8,TEAL,True)
    put(.548,.145,"Largest simulated error    .01592 at prime 163",12.3,INK,True)
    put(.049,.093,"Bars assume 10 ppm relative error and the stated local-root bound. Dots cover 34 finite products and five input conditions.",10.6)
    put(.049,.047,"These are simulations with Lab coefficients. The direct wave measurements used seven other sites.",10.6,QUIET)
    return fig


def sweep():
    data = check("sigma224.json")
    fig,put = sheet("ONE FREE WEIGHT     /     10 PPM",
                    "A stronger signal comes with a larger missing tail",
                    "Each curve shows the largest prime that passes the one-reading design test. The other included weights are known.")
    x = np.array(data["sigmas"])/10
    rows = data["models"]["matched_unit"]
    axes = [fig.add_axes([left,.30,.362,.345]) for left in (.098,.574)]
    for a in axes:
        a.set_axisbelow(True)
        a.grid(axis="y",color=LINE,lw=.8)
        a.tick_params(pad=6)
    a,b = axes
    put(.049,.698,"If every other factor is known",13.2,INK,True)
    put(.527,.698,"If the product ends at 157",13.2,INK,True)
    a.set(yscale="log",xlim=(1.16,3.02),ylim=(11,1850),yticks=[13,31,139,317,1399],
          yticklabels=["13","31","139","317","1,399"],xticks=[1.2,1.5,1.7,2,2.5,3])
    a.minorticks_off()
    b.set(xlim=(1.16,4.54),ylim=(-.4,16),yticks=[0,3,7,13],xticks=[1.2,1.7,2.5,3,3.5,4,4.5])
    for name,c,lab in (("matched_unit",TEAL,"Normalize at the probe's real part"),
                       ("fixed_unit",BLUE,"Keep the normalizer at 2.5")):
        u = data["models"][name]
        a.plot(x,[r["ideal"] for r in u],color=c,lw=1.9,marker="o",ms=3.7,label=lab)
        y = [next(g["reach"] for g in r["grid"] if g["cut"]==157) for r in u]
        b.plot(x,y,color=c,lw=1.9,marker="o",ms=3.7)
    a.axhline(139,color=BRICK,ls=(0,(4,3)),lw=1)
    a.text(2.58,169,"Prime 139",size=10,color=BRICK,weight="bold")
    a.text(2.56,37,"31",size=10.5,weight="bold",color=TEAL)
    b.text(3.46,13.5,"13",size=11,color=TEAL,weight="bold")
    b.text(3.07,7.45,"7",size=11,color=BLUE,weight="bold")
    for v in axes:
        v.set_xlabel("Real part of the gas probe",labelpad=8)
    fig.legend(*a.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.50,.222),ncol=2,
               frameon=False,fontsize=10.3)
    put(.049,.139,"At prime 139, the best tested cutoff moves from about 86 million to 4.11 billion when the normalizer stays at 2.5.",11.5,INK,True)
    put(.049,.088,"These are sufficient cutoffs for the conservative bound with unit local roots. Smaller cutoffs can work on particular data.",10.6)
    put(.049,.044,"Opposite-phase probes only. Each dot represents a separate design calculation. Zero means the rule offers no guarantee.",10.1,QUIET)
    return fig


if __name__=="__main__":
    args = options(__doc__)
    for name,f in (("SHARED_LOG.png",log_grid),("SIGMA224.png",sweep)):
        fig = f()
        buf = BytesIO()
        fig.savefig(buf,format="png")
        plt.close(fig)
        b = buf.getvalue()
        out = HERE/name
        if args.write:
            with out.open("xb") as h:
                h.write(b)
        require(b==out.read_bytes(),"Figure drift")
        print(name,len(b))
