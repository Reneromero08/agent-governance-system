"""Plot local location error and the full set of admissible weights across six archived panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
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
from matplotlib.ticker import NullLocator
from band220 import check, options, require
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK

OUT = Path(__file__).with_name("BAND220.png")


def render():
    g = check("gauge.json")
    d = check("range.json")
    xx,centers,rivals,widths = [],[],[],{"37":[],"41":[]}
    for packet,span in zip(g["rows"],d["rows"],strict=True):
        require(all(packet[k]==span[k] for k in ("packet","band","index")),"Packet")
        trials = packet["probes"][:3]
        xx.append(trials[0]["r"])
        errors = [float(Q(t["results"]["37+41"]["absolute"]))*10**6 for t in trials]
        centers.append(errors[0])
        rivals.append(min(errors[1:]))
        for k,values in widths.items():
            values.append(float(Q(span["weights"][k]["width"])))
    require(len(xx)==203 and max(centers)<5<min(rivals) and
            sum(v==4 for v in widths["41"])==39 and sum(v<=.06 for v in widths["41"])==13,"Caption drift")
    fig = plt.figure(figsize=(11.6,8.5),dpi=130,facecolor=PAPER)
    def title(y,s,size=11,color=QUIET,bold=False,x=.058):
        fig.text(x,y,s,ha="left",va="center",color=color,fontsize=size,weight="bold" if bold else "normal")
    title(.942,"A location can be clear while a prime weight stays free",20,INK,True)
    title(.897,"203 archived states   /   11 rounded inputs through 31   /   Weights at 37 and 41 can vary from \u22122 to 2")
    def panel(y,lim,ticks,threshold):
        a = fig.add_axes([.118,y,.805,.235],facecolor=PAPER)
        a.set_yscale("log")
        a.set(xlim=(207.9,220.1),xticks=range(208,221,2),ylim=lim)
        a.set_yticks(ticks,[f"{x:g}" for x in ticks])
        a.yaxis.set_minor_locator(NullLocator())
        a.spines[:].set_visible(False)
        a.tick_params(axis="both",length=0,pad=7,labelsize=10,labelcolor=QUIET)
        a.grid(color=LINE,lw=.7)
        a.axhline(threshold,c=INK,lw=1.1,ls=(0,(4,3)),zorder=2)
        a.annotate(f"{threshold:g}",xy=(220.1,threshold),xytext=(6,0),textcoords="offset points",
                   ha="left",va="center",color=INK,fontsize=10,weight="bold")
        return a
    def scatter(ax,values,color,marker):
        ax.scatter(xx,values,marker=marker,s=17,c=color,alpha=.88,linewidths=0,zorder=3)
    title(.826,"A    Every reference beats both neighbors at distance 0.0001",14,INK,True)
    title(.785,"Best possible maximum reflection error  (\u00d7 10\u207b\u2076)",10.5)
    title(.785,"\u25cf  Reference",10.5,TEAL,True,.502)
    title(.785,"\u25b2  Better of two neighbors",10.5,BRICK,True,.652)
    a = panel(.523,(.038,500),[.1,1,10,100],5)
    scatter(a,rivals,BRICK,"^")
    scatter(a,centers,TEAL,"o")
    title(.438,"B    The entire range at 41 still passes for 39 states",14,INK,True)
    title(.397,"Width of the passing interval at the reference",10.5)
    title(.397,"\u25cf  Weight at 37",10.5,TEAL,True,.502)
    title(.397,"\u25b2  Weight at 41",10.5,BRICK,True,.678)
    b = panel(.134,(.000065,7),[.0001,.001,.01,.1,1,4],.06)
    scatter(b,widths["41"],BRICK,"^")
    scatter(b,widths["37"],TEAL,"o")
    b.set_xlabel("Reference spectral parameter",labelpad=8,color=QUIET,fontsize=10.5)
    title(.043,"Dashed lines mark the location cutoff above and twice the 0.03 weight tolerance below. Both vertical axes use log scales.",9.8)
    title(.018,"Each trial receives a proposed location. The test measures local discrimination. A wider interval allows incompatible weights.",9.8)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    data = render()
    if args.write:
        with OUT.open("xb") as stream:
            stream.write(data)
    require(OUT.read_bytes()==data,"Figure drift")
