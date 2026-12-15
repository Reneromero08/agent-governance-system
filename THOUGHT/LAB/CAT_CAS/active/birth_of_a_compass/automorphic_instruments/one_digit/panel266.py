"""Show the tightest single omission on one shared transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from io import BytesIO
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from plot259 import axis,INK,TEAL,RED,GRAY,PALE,TINT,GOLD
from grade254 import load
from peel227 import mode,save,need


def layout(section,title,subtitle):
    fig = plt.figure(figsize=(13.5,8.1),dpi=144,facecolor="white")
    def text(x,y,s,n=10,c=INK,b=False,ha="left"):
        fig.text(x,y,s,color=c,weight="bold" if b else "normal",fontsize=n,
                 ha=ha,va="center")
    def bar(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    text(.042,.951,"COMPASS     /     STUDY 266         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 266"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


def display():
    r = load("exact266.json")
    p = load("path266.json")
    target = load("joint266.json")["target"]/1e6
    price = r["summary"]["upper"]/1e6
    cases = sorted((row["lower"]/1e6,row["index"]) for row in r["checks"])
    need(len(cases)==p["summary"]["forced"]==92 and price<=target<cases[0][0],"Gap")
    fig,t,bar,savefig = layout("WORST-CASE VISITS",
        "On this list, the Compass needs every reading",
        "One possible set of replies forces all 92 visits, even when the reader can change its next choice after every reply.")
    t(.043,.746,"Remove one time from the list",13,INK,True)
    t(.043,.7,"Each dot shows how far a hidden pair exceeds the limit.",10,GRAY)
    ax = fig.add_axes([.111,.29,.385,.356])
    excess = [v-target for v,j in cases]
    ax.set_yscale("log")
    ax.set(xlim=(-3,96),ylim=(.001,800),xticks=[1,23,46,69,92])
    ax.set_yticks([.001,.01,.1,1,10,100],labels=["0.001","0.01","0.1","1","10","100"])
    ax.set_ylabel("Excess in millionths, log scale",color=GRAY,fontsize=10)
    ax.set_xlabel("92 single omissions, ranked by excess",color=GRAY,fontsize=10,labelpad=8)
    ax.grid(axis="y",lw=.9,color=PALE)
    ax.tick_params(axis="both",which="both",length=0,colors=GRAY,labelsize=9,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.scatter(range(1,93),excess,s=17,c=INK,zorder=4)
    for i,xy,ha in [(1,(15,0.003),"left"),(92,(80,265),"right")]:
        x,y = cases[i-1]
        ax.scatter([i],[x-target],s=49,color=RED,zorder=5)
        ax.annotate("Time "+str(y),(i,x-target),xytext=xy,fontsize=10,color=RED,
                    ha=ha,weight="bold",arrowprops=dict(arrowstyle="-",color=RED))
    bar(.528,.205,.001,.55,PALE)
    t(.56,.746,"The closest call",13,INK,True)
    t(.56,.7,"Distance between possible midpoints, in millionths",10,GRAY)
    for i,(label,val,col) in enumerate([
            ("All 92, guaranteed at most",price,TEAL),
            ("Allowed diameter",target,INK),
            ("Skip time 9000, at least",cases[0][0],RED)]):
        y = .619-i*.092
        t(.56,y,label,11,col,i!=1)
        t(.95,y,f"{val:.6f}",14,col,True,"right")
        bar(.56,y-.047,.39,.0015,PALE)
    t(.56,.35,"Why choosing the order cannot help",11,INK,True)
    t(.56,.3,"Whichever time the reader skips, two waves agree",10,GRAY)
    t(.56,.265,"with the very same replies everywhere else.",10,GRAY)
    t(.56,.23,"Their midpoints are too far apart to certify.",10,GRAY)
    t(.056,.114,"Exact on these 92 times",11,TEAL,True)
    t(.313,.114,"With access to all 10,240 times, the minimum is still between 8 and 92 visits.",11,INK)
    t(.043,.038,"Finite double-zero model    /    Independent checks by direct root disks and residue series    /    The target is the diameter of compatible midpoints.",9,GRAY)
    return savefig()


if __name__=="__main__":
    save("MANDATORY266.png",display(),mode())
    print("Checked forced visits.",flush=True)
