"""Show the price of instructions and the outer common-shift obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from io import BytesIO
from math import sqrt, sin, cos, pi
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
        fig.savefig(data,format="png",metadata={"Software":"Compass 256"})
        plt.close(fig)
        return data.getvalue()
    return t,rect,rule,finish



def menu():
    data = load("regrade256.json")
    costs = load("menu256.json")["rule"]
    t,rect,rule,finish = page()
    t(.045,.944,"COMPASS    /    STUDY 256                     PRIME 61      \u2022      76 NUMERICAL PICARD LEVELS",10,TEAL,True)
    t(.045,.863,"One bit per sample was on the wrong wave",23,INK,True)
    t(.045,.80,"The blind fallback and the calibrated rule both spent 128,940 extra precision bits. Only the second covered every allowed error.",10.8,GRAY)
    rule(.755)
    t(.045,.707,"Levels safe to \u00b1.03 on both weights",12.2,INK,True)
    t(.55,.707,"Same budget, different orders",12.2,INK,True)
    t(.55,.654,"Level",9.5,GRAY,True)
    t(.643,.654,"Setting",9.5,GRAY,True)
    t(.753,.654,"Blind fallback",9.5,GRAY,True)
    t(.885,.654,"Fitted",9.5,GRAY,True)
    ids = data["rows"][:76]
    for j,(name,key) in enumerate((("Blind primary","switch"),("Blind fallback","gap"),("Calibrated",None))):
        y = .62-.085*j
        t(.045,y,name,10.2)
        flags = [z["safety"][key]["state"]=="pass" if key else z["safe"] for z in
                 (ids if key else costs["coarse"])]
        for i,v in enumerate(flags):
            rect(.18+.00335*i,y-.016,.00283,.032,TEAL if v else RED)
        t(.458,y,f"{sum(flags)}/76",10.2,TEAL if all(flags) else RED,True)
    for j,i in enumerate((48,57,68)):
        y = .599-j*.061
        setting,d = costs["plans"]["4"]["assigned"][i]
        b = ids[i]["trials"]["random"]["gap"]["action"][1]
        t(.55,y,i,11,INK,True)
        t(.643,y,f"\u03c3 = {setting}",10.6)
        t(.753,y,f"{b} bit"+("s" if b!=1 else ""),10.6,RED if b<d else INK)
        t(.885,y,f"{d} bits",10.6,TEAL,True)
    t(.045,.390,"Each stripe is one level in archive order. Red marks an explicit adversarial failure. All 76 random fallback trials passed.",9.7,GRAY)
    rule(.35)
    t(.045,.302,"Minimum extra precision by number of available instructions",12.3,INK,True)
    for j,z in enumerate(costs["plans"].values()):
        x = .045+.233*j
        rect(x,.137,.21,.12,TINT if j==3 else "#F1F5F7")
        t(x+.012,.222,f"{j+1} choice"+("s" if j else "")+f"    /    {z['control']} control bits",9.2,GRAY)
        t(x+.012,.172,f"{z['minimum']:,} bits",14.2,TEAL if j==3 else INK,True)
    t(.045,.088,"One pilot and one fresh packet per level, 1,535 sites each. Each instruction selects a setting and a precision depth.",9.3,GRAY)
    t(.045,.05,"The bounds apply to two fixed readers on this archive. The calibration used the graded cases and has no unseen-target score.",9.3,GRAY)
    return finish()


def disk():
    data = load("atlas256.json")
    bridge = load("bridge256.json")
    t,rect,rule,finish = page()
    t(.045,.944,"COMPASS    /    STUDY 256                     EXACT MODEL      \u2022      RADIUS 68      \u2022      ODD ANGULAR DATA",10,TEAL,True)
    t(.045,.863,"Where the wave loses the second weight",23,INK,True)
    t(.045,.798,"Each dot represents a split prime p = a\u00b2 + b\u00b2 beyond 5. The mixed term needed to recover the sum has norm 5p.",11,GRAY)
    rule(.755)
    ax = plt.gcf().add_axes([.073,.20,.421,.482])
    ax.set_aspect("equal")
    ax.set_xlim(-2,71)
    ax.set_ylim(-1,51)
    for name,r in (("both",68/sqrt(5)),("difference",68)):
        c = TEAL if name=="both" else GOLD
        z = [j*pi/400 for j in range(101)]
        xx,yy = [r*cos(w) for w in z],[r*sin(w) for w in z]
        ax.plot(xx,yy,color=c,lw=1.15)
        x,y = zip(*(row["direction"] for row in data["rows"].values() if row["mode"]==name))
        ax.scatter(x,y,s=16,color=c,edgecolors="none",zorder=5)
    ax.plot([0,68/sqrt(2)],[0,68/sqrt(2)],c=PALE,lw=1.4)
    ax.text(5,39,"5p = 4,624",color=TEAL,fontsize=10,weight="bold")
    ax.annotate("",xy=(24,18.8),xytext=(13,37),arrowprops=dict(arrowstyle="->",color=TEAL,lw=1.2))
    ax.text(56,45,"p = 4,624",color=GOLD,fontsize=10,weight="bold")
    ax.annotate("",xy=(58,35.6),xytext=(62,43.1),arrowprops=dict(arrowstyle="->",color=GOLD,lw=1.2))
    ax.set_xlabel("a",fontsize=10,color=GRAY)
    ax.set_ylabel("b",fontsize=10,color=GRAY,rotation=0,labelpad=12)
    ax.spines[["top","right"]].set_visible(False)
    for f in ("bottom","left"):
        ax.spines[f].set_color(PALE)
    ax.tick_params(colors=GRAY,labelsize=8,length=2)
    for j,(n,col,name,phrase,detail) in enumerate([
         (bridge["pairs"],TEAL,"Both weights","13 \u2264 p \u2264 881","The disk contains the p and 5p terms."),
         (bridge["differences"],GOLD,"Difference only","929 \u2264 p \u2264 4,621","A common shift leaves the entire odd wave unchanged.")]):
        y = .671-.168*j
        t(.533,y,n,22,col,True)
        t(.625,y+.012,name,13.1,INK,True)
        t(.625,y-.034,phrase,10.3,col,True)
        t(.533,y-.087,detail,9.9,GRAY)
    rect(.528,.174,.429,.187,TINT)
    t(.545,.32,"Additional information at \u00b1.03",11,TEAL,True)
    t(.545,.267,f"{data['side']['bits']:,} bits in the worst case",15.3,INK,True)
    t(.545,.214,"For 233 independent means and exact differences.",9.8,GRAY)
    rule(.123)
    t(.045,.08,"This result assumes an ideal multiplicative model with weights in [\u22122, 2] and a nonzero orientation anchor at norm 5.",9.4,GRAY)
    t(.045,.047,"The exact example shifts both outer weights by .08 in all 233 directions. No new spectral levels enter the calculation.",9.4,GRAY)
    return finish()


if __name__=="__main__":
    write = mode()
    save("MENU256.png",menu(),write)
    save("ATLAS256.png",disk(),write)
