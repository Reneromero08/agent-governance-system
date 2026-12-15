"""Show the two adjacent frequencies, the packet cost and the unresolved sampling range.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil
from io import BytesIO
from atlas256 import norms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from grade254 import load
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
        fig.savefig(data,format="png",metadata={"Software":"Compass 258"})
        plt.close(fig)
        return data.getvalue()
    return t,rect,rule,finish


def draw():
    a = load("thin258.json")
    d = a["design"]
    b = load("lower258.json")["rows"][2]
    g = load("grade258.json")
    need(sum(x["passed"][0] for x in g["archive"].values())==228,"Replay counts")
    n = d["sites"]
    t,rect,rule,finish = page()
    t(.045,.951,"COMPASS    /    STUDY 258                                         PRIMON    +    THE GEOMETRY OF KNOWABILITY",10,TEAL,True)
    t(.045,.884,"Reading the same prime weights with 79% fewer samples",21,INK,True)
    t(.045,.827,"One angular channel at real part 7. Extra precision stays at 27 bits per reading for inner weights and 31 for outer differences.",10.4,GRAY)
    rule(.786)
    t(.045,.74,"Why the closest neighbor can be rebuilt",13,INK,True)
    t(.045,.69,"The signal for prime 733 is at norm 3665. Its nearest",10,GRAY)
    t(.045,.656,"neighbor is fixed by the amplitudes at 229 and 80.",10,GRAY)
    need(3664==229*16 and 3665==5*733 and 80 in d["norms"],"Mixed norm")
    def xpos(q):
        return .064+(q-3652)*.014
    for line,y in enumerate((.453,.293)):
        rect(.057,y,.412,.002,GRAY)
        for q in norms():
            if not 3652<=q<=3679:
                continue
            keeps = q in d["norms"]
            c = TEAL if q==3665 else GOLD if not keeps else INK
            h = .078 if q==3665 else .059 if not keeps else .042
            if line and not keeps:
                rect(xpos(q)-.003,y-.003,.006,.006,PALE)
                continue
            rect(xpos(q)-.002,y,.004,h,c)
            if line==1 or q in (3653,3656,3673,3677):
                t(xpos(q),y-.028,str(q),8.6,c,True,"center")
    t(xpos(3664)-.006,.534,"3664",9,GOLD,True,"right")
    t(xpos(3665)+.008,.555,"3665",9,TEAL,True)
    t(.057,.582,"ALL FREQUENCIES",8.7,GRAY,True)
    t(.057,.38,"FITTED TERMS",8.7,GRAY,True)
    t(.057,.213,"Gold terms follow the recurrence for powers of two.",9.2,GOLD)
    rect(.503,.204,.001,.55,PALE)
    t(.535,.74,"The error guarantee survives",13,INK,True)
    t(.535,.688,"Worst error bound",9,GRAY,True)
    t(.781,.688,"Limit",9,GRAY,True,"right")
    t(.95,.688,"Stress test",9,GRAY,True,"right")
    for i,(k,key,label) in enumerate((("pairs","inner","733   /   ordered weight"),
                                      ("contrasts","outer","3701   /   signed difference"))):
        y = .634-i*.126
        v = float(F(a[k]["bound"]))
        worst = max(float(F(r[key])) for r in g["stress"] if r["depth"]==a[k]["depth"])
        t(.535,y,label,10,INK,True)
        t(.781,y,".030",10,GRAY,False,"right")
        t(.95,y,f"{worst:.5f}",10,TEAL,True,"right")
        rect(.535,y-.058,.246,.028,PALE)
        rect(.535,y-.058,.246*v/.03,.028,TEAL)
        t(.793,y-.044,f"{ceil(v*100000)/100000:.5f}",9.2,INK,True)
    t(.535,.393,"How few readings would suffice for both tasks?",10.3,INK,True)
    for i,(num,lab) in enumerate(((49152,"Study 257"),(n,"Study 258"),(b["adaptive"],"Adaptive lower bound"))):
        y = .344-i*.054
        t(.535,y,lab,9.1,GRAY)
        rect(.733,y-.011,.144*num/49152,.022,TEAL if i==1 else GRAY)
        t(.95,y,f"{num:,}",10,INK,True,"right")
    rule(.171)
    t(.045,.128,"The optimal site count is still open.",11,INK,True)
    t(.345,.128,"At depth 31 the joint task needs at least 349 adaptive readings. A fixed clock needs at least 382.",9.3,GRAY)
    t(.045,.067,"Finite Gaussian product model, radius 68, unknown log gain. The 76-level archive separately passed 228 of 228 ordered pair checks at 73, 89 and 97.",9,GRAY)
    return finish()


if __name__=="__main__":
    save("SAMPLE258.png",draw(),mode())
