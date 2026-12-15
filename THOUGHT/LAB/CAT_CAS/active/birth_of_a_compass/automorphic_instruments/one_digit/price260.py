"""Plot the necessary and sufficient precision staircases at their exact thresholds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh price260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from io import BytesIO
from fractions import Fraction as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from plot259 import axis,INK,TEAL,RED,GRAY,PALE,TINT,GOLD
from margin260 import quote,HIGH,LOW,BASE
from grade254 import load
from peel227 import mode,save,need


def page():
    v = load("margin260.json")
    need(HIGH==v["high"] and LOW==v["low"] and 32*LOW>HIGH,"Bracket")
    fig = plt.figure(figsize=(13.5,7.4),dpi=145,facecolor="white")
    def label(x,y,s,size=10,color=INK,bold=False,ha="left"):
        fig.text(x,y,s,color=color,weight="bold" if bold else "normal",
                 va="center",fontsize=size,ha=ha)
    def tile(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,color=c,lw=0,zorder=-1))
    label(.047,.95,"COMPASS     /     STUDY 260                                     WORST-CASE PRECISION",10,TEAL,True)
    label(.047,.88,"What does it cost to count the zeros?",24,INK,True)
    label(.047,.82,"Clearance is the smallest wave magnitude anywhere on the rectangle boundary. A smaller guarantee calls for finer readings.",11,GRAY)
    tile(.047,.78,.907,.002,PALE)
    label(.047,.732,"Maximum depth per log reading",13,INK,True)
    ax = axis(fig,[.094,.278,.49,.388])
    # All thresholds occur at dyadic rational multiples of BASE.
    left,right = F(1,10**5),F(1,10**12)
    grid = sorted({left,right,*[k*BASE/(1<<b) for k in (LOW,HIGH)
                              for b in range(80) if right<k*BASE/(1<<b)<left]},reverse=True)
    price = [quote(m) for m in grid]
    x = -np.log10(np.asarray(list(map(float,grid))))
    lo,hi = (np.asarray([p[j] for p in price]) for j in ("lower","upper"))
    ax.fill_between(x,lo,hi,step="post",color="#D8EFED")
    ax.step(x,hi,where="post",lw=2,color=TEAL)
    ax.step(x,lo,where="post",lw=2,color=RED)
    ax.set_xlim(5,12)
    ax.set_ylim(29,63)
    ax.set_xticks(range(5,13),[r"$10^{-"+str(i)+"}$" for i in range(5,13)])
    ax.set_yticks([30,35,40,45,50,55,60])
    ax.set_ylabel("Depth in bits",color=GRAY,labelpad=9)
    ax.set_xlabel("Guaranteed clearance, decreasing to the right",color=GRAY,labelpad=9)
    ax.text(5.13,52.3,"10,240 fixed sites suffice",fontsize=10,color=TEAL,weight="bold")
    ax.text(11.83,37.6,"Impossible even at arbitrary times",ha="right",fontsize=10,color=RED,weight="bold")
    ax.annotate("",xy=(8,47),xytext=(8,42),arrowprops=dict(arrowstyle="|-|",color=INK,lw=1.1))
    tile(.628,.25,.001,.48,PALE)
    label(.663,.732,"At clearance 0.00000001",13,INK,True)
    for i,(num,title,text,c) in enumerate([
            ("42","Necessary","Two allowed waves can agree below this.",RED),
            ("47","Sufficient with the promise","The wave cannot cross zero on the boundary.",TEAL),
            ("48","Sufficient to check directly","The estimated path can verify its own margin.",INK)]):
        y = .64-.123*i
        label(.663,y,num,21,c,True)
        label(.722,y+.019,title,10.4,c,True)
        label(.722,y-.021,text,8.7,GRAY)
    need((quote(F(1,10**8))["lower"],quote(F(1,10**8))["upper"])==(42,47),"Example")
    label(.663,.294,"The exact optimum lies in the shaded band.",10,GRAY)
    tile(.047,.072,.907,.098,TINT)
    label(.065,.135,"At most five bits separate necessity and sufficiency",12,INK,True)
    label(.065,.099,"Halving the promised clearance shifts both limits up by one bit. With no positive promise, no finite depth works uniformly.",10,GRAY)
    label(.047,.036,"Continuous free-weight model, one log-magnitude channel at real part 7. Analytic bounds only. No additional measurements.",9,GRAY)
    out = BytesIO()
    fig.savefig(out,format="png",metadata={"Software":"Compass 260"})
    plt.close(fig)
    return out.getvalue()


if __name__=="__main__":
    write = mode()
    save("PRICE260.png",page(),write)
