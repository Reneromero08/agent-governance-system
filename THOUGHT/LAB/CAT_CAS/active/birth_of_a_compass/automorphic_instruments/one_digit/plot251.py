"""Draw the measured outcomes and exact finite noise audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

from io import BytesIO
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from peel227 import HERE,mode,save


def draw():
    def load(name):
        return json.loads((HERE/(name+"251.json")).read_bytes())
    old = load("grade")["summary"]["all"]
    t = load("contrast")["table"]
    risk = load("noise")["rows"]
    attack = load("audit")["attacks"][0]
    blue,teal,amber,red = "#12334B","#077B71","#DEAB53","#C24635"
    gray,pale = "#466078","#DCE4E9"
    fig = plt.figure(figsize=(12,7.3),dpi=170,facecolor="white")
    def text(x,y,s,size=10,c=blue,bold=False):
        fig.text(x,y,s,color=c,fontsize=size,weight="bold" if bold else "normal")
    text(.055,.932,"THE COMPASS     /     PRIMON     /     STUDY 251",10,teal,True)
    text(.055,.867,"What can the odd wave tell us about three prime weights?",20,blue,True)
    text(.055,.82,"76 numerical Picard levels   /   unknown gain   /   one ramified weight and an unordered split pair   /   tolerance .03",10,gray)
    text(.055,.733,"A   |   Same waves, different instruments",13,blue,True)
    text(.055,.69,"Clean decisions, with abstentions counted separately",9.75,gray)
    text(.548,.733,"B   |   The cost of separating the errors",13,blue,True)
    text(.548,.69,"Worst error bound per level at 9.5 ppm log noise",9.75,gray)
    styles = (("pass",teal),("miss",red),("abstain",amber))
    ax = fig.add_axes((.224,.303,.265,.348))
    rows = [("Old decoder","8 readings",old["eight"]["all"]),
            ("First policy","768 or 1,536",old["clean"]["all"]),
            ("Channel 64","768 readings",t["64.4.0"]["clean"]["summary"]["status"]),
            ("Channel 64","1,535 readings",t["64.4.1"]["clean"]["summary"]["status"])]
    for j,(name,cost,row) in enumerate(rows):
        left = 0
        for kind,color in styles:
            width = row.get(kind,0)
            ax.barh(j,width,.53,left=left,color=color)
            left += width
        ax.text(-4,j-.085,name,ha="right",va="center",weight="bold",fontsize=10,color=blue)
        ax.text(-4,j+.16,cost,ha="right",va="center",fontsize=8.8,color=gray)
        ax.text(3,j," / ".join(str(row.get(k,0)) for k,c in styles),ha="left",va="center",
                fontsize=10,weight="bold",color="white")
    ax.set(xlim=(0,76),ylim=(3.5,-.5))
    ax.axis("off")
    ax.legend(handles=[Patch(color=c,label=k.title()) for k,c in styles],
              ncol=3,fontsize=9.2,loc="upper center",bbox_to_anchor=(.32,-.03),
              frameon=False,handlelength=1,handleheight=.8,columnspacing=1.4)
    bx = fig.add_axes((.605,.302,.337,.336))
    for label,k,c,m in [("Separate","independent",red,"o"),("Shared","shared",teal,"o")]:
        x = np.arange(len(risk))
        y = np.array([r[k] for r in risk])/1e12
        bx.scatter(x,y,s=23 if k=="independent" else 12,c=c,marker=m,lw=0,label=label,zorder=4)
    bx.axhline(.03,color=blue,ls="--",lw=1.05)
    bx.text(0,.0312,".03 cutoff",fontsize=9,color=blue)
    bx.annotate("Level 57",xy=(57,risk[57]["independent"]/1e12),xytext=(36,.0347),
                arrowprops=dict(arrowstyle="-",color=gray,lw=.8),fontsize=9,color=gray)
    bx.set(xlim=(-2,77),xticks=[0,15,30,45,60,75],ylim=(0,.037),yticks=[0,.01,.02,.03])
    bx.grid(axis="y",color=pale,lw=.7)
    bx.tick_params(colors=gray,length=0,labelsize=8.5,pad=5)
    bx.spines[:].set_visible(False)
    bx.set_xlabel("Archived level ID",color=gray,fontsize=9,labelpad=7)
    bx.legend(loc="upper right",bbox_to_anchor=(1.04,.82),ncol=1,frameon=False,fontsize=8,handletextpad=.15)
    fig.add_artist(plt.Line2D([.055,.946],[.195,.195],lw=1,color=pale))
    text(.055,.144,"Same noise, shared across the two moments",12,blue,True)
    text(.055,.101,"The rational reader covers 76/76 at 9.5 ppm. On level 57 the bound shrinks from %.5f to %.5f."%(
        risk[57]["independent"]/1e12,risk[57]["shared"]/1e12),10,gray)
    text(.055,.061,"A specific %.1f ppm disturbance misses by %.6f. The audit is conditional on the archived tapes and reference intervals."%(
        attack[0]/1e6,float(attack[2])),10,gray)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass 251"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    save("ODD251.png",draw(),mode())
