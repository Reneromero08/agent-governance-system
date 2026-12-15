"""Display the fixed-channel precision limits and the held-out prime bids.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from grade256 import load
from peel227 import mode,save,need

INK = "#112F46"
TEAL = "#007B71"
GOLD = "#AC6005"
RED = "#B74628"
GRAY = "#405B72"
PALE = "#DFEAED"
TINT = "#ECF6F5"


def page():
    fig = plt.figure(figsize=(13,7.7),dpi=140,facecolor="white")
    def t(x,y,v,n=10,c=INK,b=False,ha="left"):
        fig.text(x,y,str(v),color=c,weight="bold" if b else "normal",
                 fontsize=n,ha=ha,va="center")
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    def rule(y):
        rect(.045,y,.91,.0017,PALE)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 257"})
        plt.close(fig)
        return data.getvalue()
    return t,rect,rule,finish



def frontier():
    u = load("limits257.json")["rows"]
    v = load("residual257.json")["prices"]
    outer = load("outer257.json")
    t,rect,rule,finish = page()
    fig = plt.gcf()
    t(.045,.948,"COMPASS    /    STUDY 257                 FINITE GAUSSIAN MODEL     \u00b7     ANGULAR ORDER 64     \u00b7     REAL PART 7",10,TEAL,True)
    t(.045,.868,"One wave packet, two precision limits",24,INK,True)
    t(.045,.806,"Each line joins a necessary depth (dark dot) to a sufficient depth. The vertical scale counts extra bits per reading.",11,GRAY)
    rule(.765)
    for side,source,hue,flag,title in ((0,u,TEAL,733,"73 inner primes    /    both ordered weights"),
                                     (1,outer["rows"],GOLD,3701,"233 outer primes    /    difference only")):
        left = .045+.472*side
        t(left,.716,title,11.8,INK,True)
        ax = fig.add_axes([left+.034,.348,.382,.304])
        x = sorted(map(int,source))
        y = [source[str(p)]["lower"] for p in x]
        z = [v[str(p)] if not side else source[str(p)]["upper"] for p in x]
        need(max(y)==max(z)==(27 if not side else 31),"No match")
        ax.vlines(x,y,z,color=hue,lw=1.45 if not side else 1.12,alpha=.82)
        ax.scatter(x,y,s=7,color=INK,zorder=4)
        ax.scatter(x,z,s=10,color=hue,zorder=3)
        ax.set_axisbelow(True)
        ax.axhline(max(y),color=hue,alpha=.4,ls="--",lw=1.2)
        ax.scatter([flag],[max(y)],marker="o",s=83,edgecolor="white",color=hue,zorder=6)
        ax.text(flag-25*(side*2+1),max(y)+1.5,f"{flag}  /  {max(y)} bits",ha="right",
                color=hue,weight="bold",fontsize=10)
        ax.set_ylim(7,35)
        ax.set_yticks([8,16,24,32])
        ax.set_xticks([13,200,400,600,800] if not side else [1000,2000,3000,4000])
        ax.grid(axis="y",lw=.7,color=PALE)
        ax.tick_params(axis="both",length=0,pad=5,colors=GRAY,labelsize=9.3)
        for a in ax.spines.values():
            a.set_visible(False)
        ax.set_xlabel("Split prime",color=GRAY,fontsize=10)
    rect(.045,.105,.91,.142,TINT)
    t(.065,.204,"Why the right panel stops at differences",11.4,INK,True)
    t(.065,.156,"Equal shifts of both outer weights leave every odd reading unchanged.",10,GRAY)
    t(.614,.204,"To recover all 614 weights",11.4,INK,True)
    t(.614,.156,"33 bits per site + 1,414 bits for the means",10,TEAL,True)
    t(.045,.052,"Depth counts halvings of a 9.5 ppm raw log error cap at 49,152 sites. Accuracy is \u00b1.03. The two limits fix the channel and damping.",9.3,GRAY)
    return finish()


def trial():
    t,rect,rule,finish = page()
    settled = load("settle257.json")
    joint = settled["summary"]["0"]
    sched = load("menu257.json")["schedule"]
    cheap = sched["plans"]["0.3"]
    raw = load("grades257.json")["summary"]["0"]
    t(.045,.945,"COMPASS    /    STUDY 257             ARCHIVE TEST     \u00b7     76 PICARD LEVELS     \u00b7     PRIMES 73, 89, 97",10,TEAL,True)
    t(.045,.862,"Two levels needed a different measurement",23,INK,True)
    t(.045,.805,"The pilot flagged levels 48 and 57. On both, the estimate at 97 missed even without added noise at settings 4 and 5.",10.9,GRAY)
    rule(.76)
    t(.045,.708,"Extra precision bits across 76 levels",12.8,INK,True)
    t(.527,.707,"Safe",10,GRAY,True)
    for i,(label,k) in enumerate((("Always 6","constant6"),("Frozen main","adjust"),("Span alone","span"),
                                  ("Always 4","constant4"),("Fitted menu",None))):
        y = .637-.073*i
        amount = joint[k]["trial"]["random"]["bits"] if k else cheap["upper"]
        count = joint[k]["safety"]["pass"] if k else 76
        color = RED if count<76 else GOLD if k is None else TEAL
        t(.045,y,label,10,INK,True)
        rect(.169,y-.015,.239*amount/1516580,.03,color)
        t(.50,y,f"{amount:,}",10.1,color,True,"right")
        t(.527,y,f"{count}/76",10.1,color,True)
    t(.632,.708,"How the joint result changed",12.3,INK,True)
    t(.632,.638,"First reference",10,INK,True)
    t(.942,.638,"73 safe   /   3 open",10,GOLD,True,"right")
    t(.632,.565,"Tighter reference",10,INK,True)
    t(.942,.565,"76 safe",10,TEAL,True,"right")
    t(.632,.492,"Reversed pairs",10,INK,True)
    t(.942,.492,"0 / 380 passed",10,RED,True,"right")
    t(.632,.419,"Shifted identities",10,INK,True)
    t(.942,.419,"0 / 380 passed",10,RED,True,"right")
    t(.632,.346,"The original 380 predictions stayed fixed.",9.8,GRAY)
    rect(.045,.117,.91,.148,TINT)
    t(.063,.221,"Leave one level out before fitting a two-action rule",11.3,INK,True)
    t(.063,.17,"One best cut missed both hard levels. Keeping every consistent cut protected all 76 and upgraded level 67 unnecessarily.",10.2,GRAY)
    t(.045,.065,"All bars use 1,535 pilot + 1,535 fresh sites per level. Setting messages are separate. The fitted menu uses retrospective calibration.",9.4,GRAY)
    need(settled["summary"]["0"]["adjust"]["score"]=={"pass":380} and
         raw["adjust"]["safety"]=={"pass":73,"open":3} and sched["conservative"]==732195,
         "Chart data")
    return finish()


if __name__=="__main__":
    write = mode()
    save("FRONTIER257.png",frontier(),write)
    save("TRIAL257.png",trial(),write)
