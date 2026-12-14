"""Show the aggregate error ratio and the individual threshold for each new form.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
import json
from figure_filter224 import sheet,plt,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER,np
from peel227 import HERE, P, mode, save
from joint228 import PACKETS
from bias228 import pair


def read(name):
    return json.loads((HERE/(name+"228.json")).read_bytes())


def draw():
    ref,d = read("hecke"),read("bias")
    cross = read("crossover")["groups"]["new"]["by_id"]
    forms = sorted(cross,key=int)
    denom = ref["scale"]
    truth = np.array([v["values"][P.index(127)]/denom for v in ref["rows"]])
    def gain(u):
        a,b = np.array([pair(d["curve"],d["rows"][n],u) for n in PACKETS]).T
        return max(abs(a-truth))/max(abs(b-truth))
    fig,put = sheet("BIAS AT 127     /     FIVE NEW MAASS FORMS",
         "When does a correction start to hurt?",
         "A bias aimed at 127 has opposite effects on different forms. The largest error in the group still falls for either sign.")
    put(.049,.695,"Gain in the group\u2019s worst error",13.6,INK,True)
    put(.049,.647,"Original peak divided by corrected peak",10.7,QUIET)
    put(.535,.695,"First reversal for each form",13.6,INK,True)
    put(.535,.647,"Past the dot, the marked bias makes the correction worse.",10.4,QUIET)
    ax = fig.add_axes([.096,.32,.352,.278])
    b = fig.add_axes([.613,.32,.296,.278])
    x = np.geomspace(.01,10,190)
    for a in (ax,b):
        a.set_xscale("log")
        a.set_xlim(.008,13)
        a.set_xticks([.01,.1,1,10],["0.01","0.1","1","10"])
        a.tick_params(axis="both",pad=7)
        a.grid(axis="x",lw=.85,color=LINE)
        a.set_axisbelow(True)
        a.set_xlabel("Targeted bias  (ppm)",labelpad=6)
    ax.set_yscale("log")
    ax.set_ylim(.84,240)
    ax.set_yticks([1,3,10,30,100],["1\u00d7","3\u00d7","10\u00d7","30\u00d7","100\u00d7"])
    ax.grid(axis="y",color=LINE,lw=.85)
    ax.minorticks_off()
    b.minorticks_off()
    ax.axhline(1,c=QUIET,ls="--",lw=1)
    ax.plot(x,[gain(u) for u in x],color=TEAL,lw=2.6,label="Bias A  (+)")
    ax.plot(x,[gain(-u) for u in x],color=BRICK,lw=2.1,ls="--",label="Bias B  (\u2212)")
    ax.legend(loc="upper right",frameon=False,fontsize=10)
    b.set_ylim(-.48,4.48)
    b.set_yticks(range(5),["Form "+n for n in reversed(forms)])
    for j,n in enumerate(reversed(forms)):
        m = cross[n]
        u = (m["lower"]+.5)*1e-7
        col = TEAL if m["sign"]==1 else BRICK
        b.hlines(j,.01,10,color=LINE,lw=2)
        b.hlines(j,u,10,color=col,alpha=.85,lw=2)
        b.scatter(u,j,s=66,c=col,zorder=3,edgecolors=PAPER)
        b.annotate(("A" if m["sign"]==1 else "B")+f"   {u:.4f}",(u,j),
                   xytext=(10,0),textcoords="offset points",va="center",size=10.5,
                   color=col,weight="bold",bbox=dict(fc=PAPER,ec="none",pad=.8))
    put(.049,.145,"At 0.01 ppm every form benefits. At 10 ppm each benefits for only one sign.",13,TEAL,True)
    put(.049,.092,"The earliest reversal is at 0.033827 ppm on form 11. The peak over all five forms remains smaller throughout the tested range.",10.35)
    put(.049,.046,"Each curve uses the same 31,678 log magnitudes per form. The four small weights are re-estimated at every bias.",10,QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    write = mode()
    save("CROSSOVER228.png",draw(),write)
