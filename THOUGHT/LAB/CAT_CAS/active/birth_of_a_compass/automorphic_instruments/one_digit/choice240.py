"""Display the three competing rank assignments that prompted a second measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh choice240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from bound235 import load
from figure_filter224 import sheet,INK,TEAL,BRICK,LINE,QUIET,BLUE,PAPER
from figure229 import finish
from read239 import P
from peel227 import save,need,mode


def chart():
    g = load("select240.json")["groups"]["mixed"]
    f,twin = g["flags"]
    need(g["probes"]==31746 and g["n"]==g["guaranteed"]==31744,"Counts")
    need(f["before"]==[[[0,0],[4]],[[1,0],[1,5]]] and
         f["after"]==[[[0,0],[4]],[[1,0],[5]]],"Alternatives")
    a = load("extend240.json")["records"]["single"]["ambiguous"]
    need(a[str(f["index"])]["p"]==4 and a[str(twin["index"])]["p"]==3,"Actual")
    fig,put = sheet("ADAPTIVE REPLAY     /     240",
        "A different reply would have left two answers",
        "Mixed triple "+format(f["index"],",")+". Probe 7 leaves three ways to connect the same ranks. All three give the same y message.")
    data = ((4,"Even    /    actual","Still fits",TEAL),(5,"Odd    /    possible","Still fits",BLUE),
            (1,"Odd    /    possible","Ruled out",BRICK))
    for j,(p,title,note,color) in enumerate(data):
        mid = .194+.306*j
        put(mid,.693,title,12.9,color,True,ha="center")
        ax = fig.add_axes([mid-.10,.324,.20,.295])
        ax.set_xlim(-.38,1.38)
        ax.set_ylim(-.37,2.37)
        ax.set_axis_off()
        for i,k in enumerate(P[p]):
            ax.plot([0,1],[2-i,2-k],lw=2.25,c=color,zorder=1)
            for x,v in ((0,i),(1,k)):
                ax.scatter([x],[2-v],s=346,fc=PAPER,ec=color,lw=1.35,zorder=2)
                ax.text(x,2-v,str(v+1),color=color,weight="bold",ha="center",va="center",zorder=3)
        for x,name in ((-.057,"x"),(.057,"y")):
            put(mid+x,.637,name,10.9,QUIET,True,ha="center")
        put(mid,.270,"After probe 6",10.2,QUIET,ha="center")
        put(mid,.227,note,11.3,color,True,ha="center")
    put(.049,.138,"Checking every possible reply triggered the second probe on just 2 of 31,744 triples.",12.4,INK,True)
    put(.049,.086,"Both actual replies were even. Without the extra measurement the two odd alternatives would share a message.",10.6)
    put(.049,.038,"Retrospective replay. Triple "+format(twin["index"],",")+" is the conjugate case. The decision used only the measured lists, before either rank message.",9.3,QUIET)
    return finish(fig)


if __name__=="__main__":
    save("CHOICE240.png",chart(),mode())
