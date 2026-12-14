"""Plot the measured effects of drift and the two sides of the theoretical height interval.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


import json
from math import log
from matplotlib.patches import Rectangle
from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER,np
from figure229 import finish
from peel227 import HERE,mode,need,save


def data(stem):
    return json.loads((HERE/(stem+"231.json")).read_bytes())


def drift():
    bounds = data("drift")["tables"]
    grades = data("grade")["results"]
    names = ("four","neon","compact","wide")
    fig,put = sheet("CALIBRATION     /     48 FRESH PRODUCTS",
                    "Four readings can survive a drifting clock",
                    "The last two designs sample four angular channels at one height. All channels share an unknown gain.")
    put(.049,.698,"Position error covered by the bound",13.2,INK,True)
    put(.049,.642,"Independent",10.6,BLUE,True)
    put(.187,.642,"Shared",10.6,TEAL,True)
    put(.28,.642,"Parts per million, log scale",10.1,QUIET)
    put(.572,.698,"What survived a 0.1% clock error?",13.2,INK,True)
    put(.572,.642,"Weights inside .03 in both directions of drift",10.3,QUIET)
    a = fig.add_axes([.195,.289,.326,.302])
    b = fig.add_axes([.573,.289,.376,.302])
    y = np.arange(4)
    a.set_xscale("log")
    a.set(xlim=(.06,10500),yticks=y,yticklabels=["4 heights","7 heights  (Neon)","4 angles  |n| \u2264 168","4 angles  |n| \u2264 340"])
    a.set_xticks([.1,1,10,100,1000,10000],[".1","1","10","100","1,000","10,000"])
    a.tick_params(axis="y",pad=9)
    a.minorticks_off()
    for ax in a,b:
        ax.set_axisbelow(True)
        ax.set_ylim(3.55,-.55)
    a.grid(axis="y",color=LINE)
    a.axvline(1000,color="#B3BFBD",lw=.85,ls=(0,(3,3)),zorder=0)
    bands = {mode:np.array([bounds[n]["thresholds"][mode]["ppb"]/1000 for n in names])
             for mode in ("common","independent")}
    a.hlines(y,bands["independent"],bands["common"],lw=2,color="#A9BFC4")
    for kind,c,m in (("independent",BLUE,"s"),("common",TEAL,"o")):
        xs = bands[kind]
        a.scatter(xs,y,color=c,s=46,marker=m,zorder=4)
        for i,v in enumerate(xs):
            text = f"{v:.3f}" if v<1 else f"{v:,.1f}" if v<100 else f"{int(v):,}"
            a.annotate(text,(v,i),xytext=(0,-14 if kind=="independent" else 9),
                       textcoords="offset points",ha="center",size=9,c=c,weight="bold",bbox={"facecolor":PAPER,"edgecolor":"none","pad":.2})
    hits = [grades[n]["fresh"]["contrast"]["hit"] for n in names]
    need(hits==[1,85,144,144],"Wrong stress arm")
    b.set(xlim=(0,184),yticks=[],xticks=[0,48,96,144])
    b.barh(y,[144]*4,color="#E8EDEA",height=.34)
    b.barh(y,hits,color=[BRICK,BRICK,TEAL,TEAL],height=.34)
    for i,v in enumerate(hits):
        b.text(149,i,f"{v} / 144",va="center",size=10,weight="bold")
    put(.049,.145,"The four original heights lost 143 targets. Both angular designs kept all 144.",12.6,TEAL,True)
    put(.049,.092,"The bound allows 10 ppm magnitude error. The comparison on the right changes only the positions by a shared \u00b11,000 ppm.",10.3)
    put(.049,.046,"Real part 6, bounded real weights. Each target counts once. A larger angular index is a cost in a different measurement coordinate.",9.9,QUIET)
    return finish(fig)


def height():
    w = data("height")["values"]
    lo,hi = [w[k]/w["scale"] for k in ("height_lower","height_upper")]
    fig,put = sheet("ANGULAR CHANNELS     /     EXACT HEIGHTS",
                    "How close to zero can a split prime be read?",
                    "At zero, exchanging the weights at 2 + i and 2 \u2212 i leaves every angular magnitude unchanged. A small height breaks the tie.")
    put(.049,.698,"Two worlds can share every report",13,INK,True)
    put(.049,.644,"Upper bound on relative error at their midpoint, ppm",10,QUIET)
    put(.551,.698,"Four ideal measurements at .025912",13,INK,True)
    put(.551,.644,"Within each pair only one target cosine changes.",10.2,QUIET)
    a = fig.add_axes([.09,.29,.372,.287])
    t = np.linspace(0,.04,501)
    q = w["envelope"]/10**18
    v = 1e6*np.expm1(np.sin(log(5)*t/2)*q/(1-q*q))
    a.set(xlim=(0,.04),ylim=(0,16),yticks=[0,5,10,15],xlabel="Maximum absolute height")
    a.set_xticks([0,.01,.02,.03,.04],["0",".01",".02",".03",".04"])
    a.axvspan(0,lo,color="#F8EAE3")
    a.plot(t,v,lw=2.4,c=BRICK)
    a.axhline(10,ls="--",color=QUIET,lw=1)
    a.vlines(lo,0,10,color=BRICK,lw=1,linestyles="dotted")
    a.scatter([lo],[w["swap_bound"]/1e12],color=BRICK,s=42,zorder=4)
    a.text(.0012,11,"10 ppm allowance",color=QUIET,size=9.7)
    a.text(.0267,2.2,".025885",color=BRICK,size=10,weight="bold")
    b = fig.add_axes([.575,.258,.371,.324])
    b.axis("off")
    b.set(xlim=(-.65,3.18),ylim=(-.12,5.25))
    for j,tit in enumerate(("1 + i","2 + i","2 \u2212 i")):
        b.text(j+.47,4.78,tit,ha="center",va="center",weight="bold",size=11.6)
    for i,row in enumerate((("+u","+s","0"),("+u","\u2212s","0"),("\u2212u","0","+s"),("\u2212u","0","\u2212s"))):
        y = 3.7-i-(.16 if i>1 else 0)
        b.text(-.32,y,"ABCD"[i],ha="center",va="center",size=10.4,weight="bold",color=QUIET)
        for j,x in enumerate(row):
            c = "#E7ECE9" if j==0 else TEAL if x.startswith("+") else BRICK if x!="0" else "#F0F2EE"
            b.add_patch(Rectangle((j+.01,y-.435),.92,.87,color=c))
            b.text(j+.47,y,x,ha="center",va="center",size=12.7,
                   color=PAPER if j and x!="0" else INK,weight="bold")
    put(.049,.145,"At .025885 no number of readings guarantees recovery. At .025912 four suffice in principle.",12.0,TEAL,True)
    put(.049,.092,"Here s = sin(t log 5) and u = cos(t log 2 / 2). The first difference isolates 2 + i. The second isolates 2 \u2212 i.",10.4)
    put(.049,.046,"The four patterns can be approximated by integer angular indices. Their required size is unknown. The implemented instruments use height 1.",9.8,QUIET)
    return finish(fig)


if __name__=="__main__":
    write = mode()
    for filename,draw in (("POSITION231.png",drift),("HEIGHT231.png",height)):
        save(filename,draw(),write)
