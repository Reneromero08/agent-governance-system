"""Plot the shared inaccurate weight and the disjoint accuracy interval for packet four.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_cutoff224.py --check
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
from matplotlib.patches import Rectangle

from digitbase import HERE, check, options, require
from figure_shift212 import PAPER, INK, TEAL, BRICK, LINE, QUIET

OUT = HERE/"CUTOFF224.png"
BLUE = "#366480"


def render():
    f = check("packet224.json")
    source = check("tail_transfer.json")
    x,guess = float(Q(f["witness"])),float(Q(f["guess"]))
    box = {k:list(map(lambda s:float(Q(s)),f[k])) for k in ("short","long","shared","accurate")}
    require(f["packet"]==4 and f["prime"]==139 and box["accurate"][1]<box["long"][0]<box["short"][0]<
            x<box["long"][1]<box["short"][1] and box["shared"]==[box["short"][0],box["long"][1]],
            "Case drift")
    examples = source["summary"]["principal"]["misleading"]
    require(examples["n"]==5 and examples["outcomes"]["overlap"]==4,"Comparison changed")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":INK,
                         "xtick.color":QUIET,"ytick.color":INK})
    fig = plt.figure(figsize=(12.6,7.7),dpi=148,facecolor=PAPER)

    def put(x,y,label,s=11,c=INK,b=False,**options):
        fig.text(x,y,label,va="center",fontsize=s,color=c,weight="bold" if b else "normal",**options)

    def rule(y):
        fig.add_artist(Line2D([.052,.948],[y,y],lw=1,color=LINE,transform=fig.transFigure))
    put(.052,.945,"COMPASS    /    PRIMES AND WAVES",10,TEAL,True)
    put(.948,.945,"BAND   224\u2013226      /      PACKET   4      /      PRIME   139",10,QUIET,True,ha="right")
    put(.05,.864,"Two cutoffs can agree on the wrong weight",24,INK,True)
    put(.052,.798,"Only the weight at 139 can move. The longer product adds the fitted terms at 149, 151 and 157.",12,QUIET)
    rule(.752)
    a = fig.add_axes([.248,.376,.690,.306],facecolor=PAPER)
    a.spines[:].set_visible(False)
    a.set(xlim=(-1.915,-.41),ylim=(-.5,3.82),yticks=[3,2,1,0],
          yticklabels=["Within \u00b10.03","Passes through 139","Passes through 157","Passes both"])
    a.set_xticks([-1.8,-1.6,-1.4,-1.2,-1,-.8,-.6])
    a.tick_params(axis="both",length=0,pad=10)
    a.grid(axis="x",color=LINE,lw=.75)
    a.set_axisbelow(True)
    for y,k,c in ((3,"accurate",TEAL),(2,"short",BLUE),(1,"long",BLUE),(0,"shared",BRICK)):
        l,r = box[k]
        a.add_patch(Rectangle((l,y-.16),r-l,.32,facecolor=c,edgecolor="none",zorder=3))
    a.plot([guess,guess],[2.65,3.35],color=TEAL,lw=1.6,zorder=4)
    a.text(guess+.075,3,"Reference near \u22121.76542",va="center",size=10.9,weight="bold",color=TEAL)
    a.plot([x,x],[-.35,2.43],lw=1.6,color=BRICK,ls=(0,(3,2)),zorder=4)
    a.scatter([x]*3,[0,1,2],s=53,ec=PAPER,fc=BRICK,zorder=5,lw=1.4)
    a.text(x+.085,.02,"Shared fit   \u22121.07",va="center",size=11,weight="bold",color=BRICK)
    put(.052,.289,"Worst relative error across seven sites on both original meshes",12.7,INK,True)
    put(.948,.289,"PASS BELOW 10 ppm",10,QUIET,True,ha="right")
    for j,k in enumerate(("original","witness")):
        first,second = [r[k][1]/10**6 for r in f["rows"][:2]]
        row = ("Original estimate   \u22121.76542" if j==0 else "Shared fit                \u22121.07")
        y = .224-.051*j
        put(.052,y,row,11.5,INK if j==0 else BRICK,True)
        put(.427,y,f"Through 139      {first:.3f} ppm",11,QUIET)
        put(.736,y,f"Through 157      {second:.3f} ppm",11,QUIET)
    rule(.12)
    put(.052,.083,"Four of five misleading fits at 139 survived the longer cutoff in this band.",12.5,INK,True)
    put(.052,.038,"Selected numerical example. The reference comes from three coefficient estimates. The shared fit was chosen after disclosure.",9.6,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    result = render()
    if args.write:
        with OUT.open("xb") as dst:
            dst.write(result)
    require(result==OUT.read_bytes(),"Figure drift")
    print(OUT.name,len(result))
