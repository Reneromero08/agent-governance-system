"""Draw the relative transfer result and the retrospective precision comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from io import BytesIO
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.patches import Rectangle

from peel227 import HERE,mode,save


def draw():
    def rows(stem):
        return json.loads((HERE/(stem+"252.json")).read_bytes())["rows"]
    policy,audit = rows("policy"),rows("audit")
    ink,teal,red,gray,pale = "#102E45","#007C71","#C04A31","#466078","#DDE6EA"
    fig = plt.figure(figsize=(12.6,7.6),dpi=145,facecolor="white")
    def label(x,y,s,size=10,c=ink,bold=False,align="left"):
        fig.text(x,y,s,color=c,fontsize=size,weight="bold" if bold else "normal",ha=align)
    def rule(x1,x2,y):
        fig.add_artist(plt.Line2D([x1,x2],[y,y],lw=1,color=pale))
    label(.054,.934,"THE COMPASS     /     PRIMON     /     STUDY 252",10,teal,True)
    label(.054,.866,"Six small gaps made the new prime predictions fragile",21,ink,True)
    label(.054,.818,"All 152 ordered pairs at norms 17 and 29 passed on the recorded waves. At 9.5 ppm, 11 pairs on six levels could fail.",11,gray)
    rule(.054,.95,.782)
    label(.054,.726,"A    The six closest norm-5 pairs",13,ink,True)
    label(.054,.684,"Larger error across both targets, one point per level",9.6,gray)
    ax = fig.add_axes((.102,.307,.46,.335))
    ax.set_yscale("log")
    ax.set(xlim=(0,3.85),ylim=(.010,.56),xticks=[0,.5,1,1.5,2,2.5,3,3.5])
    ax.set_yticks([.01,.03,.1,.3],labels=[".01",".03",".10",".30"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color=pale,lw=.7)
    ax.tick_params(colors=gray,length=0,labelsize=9,pad=6)
    ax.axhline(.03,color=ink,ls=(0,(4,3)),lw=1.0)
    ax.text(3.78,.0335,".03 limit",ha="right",color=ink,fontsize=9.4)
    ax.set_xlabel("Estimated gap between the norm-5 weights",color=gray,fontsize=9.8,labelpad=10)
    for w,a in zip(policy,audit,strict=True):
        x = w["anchor"]/1e12
        bad = w["floor"]>0
        y = max(a["scores"][p]["stress"]["full"] if bad else a["scores"][p]["base"]
                for p in ("17","29"))/1e12
        ax.scatter(x,y,s=51 if bad else 30,c=red if bad else teal,
                   marker="D" if bad else "o",edgecolors="white",linewidths=.7,zorder=4)
        j = w["level"]
        if j in (57,48,71):
            point = {57:(.71,.424),48:(.72,.223),71:(1.5,.054)}[j]
            ax.annotate("Level "+str(j),(x,y),xytext=point,color=gray,fontsize=9.2,
                        arrowprops=dict(arrowstyle="-",color=gray,lw=.8))
    ax.scatter([],[],s=40,c=teal,label="70 safe upper bounds")
    ax.scatter([],[],s=40,c=red,marker="D",label="6 actual attacks (lower bounds)")
    ax.legend(loc="upper right",frameon=False,fontsize=9.1,labelcolor=gray,handletextpad=.3)
    label(.611,.726,"B    Precision needed to pass",13,ink,True)
    label(.611,.684,"Each extra bit halves the allowed log error.",9.6,gray)
    cols = [.614,.74,.832,.946]
    def row(y,vals,color=ink,bold=False,size=10):
        for j,(x,s) in enumerate(zip(cols,vals,strict=True)):
            label(x,y,str(s),size,color,bold,"right" if j else "left")
    row(.623,["Level","Gap","Rule","Minimum"],gray,True,9.5)
    rule(.611,.948,.604)
    for j,w in enumerate(sorted((w for w in policy if w["floor"]),key=lambda w:w["anchor"])):
        row(.564-.043*j,[w["level"],"%.3f"%(w["anchor"]/1e12),w["choice"],w["floor"]])
    row(.305,["Other 70","",sum(w["choice"] for w in policy if not w["floor"]),0],gray)
    fig.add_artist(Rectangle((.604,.231),.352,.052,transform=fig.transFigure,color="#E6F3F0",zorder=-1))
    row(.247,["Sum","",sum(w["choice"] for w in policy),sum(w["floor"] for w in policy)],teal,True)
    rule(.054,.95,.197)
    label(.054,.139,"All 76 levels pass after refinement",12,ink,True)
    label(.054,.096,"The calibrated rule spends 35,305 additional bits across the stored readings. The hindsight minimum is 21,490 for this reader.",10,gray)
    label(.054,.054,"Conditional numerical Picard model   /   1,535 log magnitudes per level   /   uniform extra precision within a level   /   no new levels",9.4,gray)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass 252"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    save("TRANSFER252.png",draw(),mode())
