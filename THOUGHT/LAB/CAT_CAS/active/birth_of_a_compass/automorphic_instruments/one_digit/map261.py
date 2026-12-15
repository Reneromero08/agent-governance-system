"""Plot the 417 disks and the ambiguity of two split roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh map261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from io import BytesIO
from fractions import Fraction as F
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
    text(.042,.951,"COMPASS     /     STUDY 261         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 261"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


def sky():
    s = load("locate261.json")
    grade = load("grade261.json")
    t = s["summary"]
    m = t["moments"]
    dots = [(x/s["xy"],y/s["xy"],p["radius"]) for w in s["rows"]
            for p in w["moments"]["arms"]["packed"] for x,y in [p["center"]]]
    need(grade["summary"]["full"]==len(dots)==417,"Roster")
    fig,txt,bar,finish = layout("76 ARCHIVED WAVES","Where the Compass found all 417 zeros",
        "Each dot marks a certified disk center in the complex plane. The observer received log magnitudes on the line at real part 7.")
    txt(.042,.752,"All 76 maps superimposed",14,INK,True)
    a = axis(fig,[.084,.256,.361,.44])
    x,y,h = np.array(dots).T
    for mask,c,n in ((h<=1000,TEAL,16),((h>1000)&(h<=3000),GOLD,19),(h>3000,RED,50)):
        a.scatter(x[mask],y[mask],s=n,alpha=.82,facecolor=c,edgecolor="white",lw=.4,zorder=4)
    a.set(xlim=(.45,3.02),ylim=(.32,12.7),xticks=np.arange(.5,3.01,.5),yticks=np.arange(2,13,2))
    a.set_xlabel("Real part",color=GRAY)
    a.set_ylabel("Imaginary part",color=GRAY)
    for l,c,x in (("347 within .001",TEAL,.055),("68 more within .003",GOLD,.184),("2 wider",RED,.362)):
        txt(x,.186,l,10,c,True)
    txt(.499,.752,"How the search improved",14,INK,True)
    txt(.499,.706,"Same 10,240 readings per wave throughout",10,GRAY)
    for j,(label,k) in enumerate((("Original grid, fixed radius",t["grid"]["fixed"]),
                                   ("Grid with local error bounds",t["grid"]["packed"]["issued"]),
                                   ("Boundary moments alone",m["primary"]),
                                   ("Moments plus subdivision",m["packed"]["issued"]))):
        y=.644-.055*j
        txt(.499,y,label,11)
        txt(.858,y,str(k),12,TEAL if j==3 else INK,True,"right")
        txt(.95,y,str(417-k)+" left",10,GRAY,False,"right")
    bar(.499,.437,.455,.0018,PALE)
    txt(.499,.392,"What the error bound buys",13,INK,True)
    txt(.499,.35,"Disks certified within .003 at the same proposed centers",10,GRAY)
    for j,(label,kind,c) in enumerate((("Uniform","uniform",GRAY),("Slowest decay","slow",GOLD),
                                       ("Per-frequency caps","packed",TEAL))):
        k=m[kind]["at_three"]
        y=.301-.051*j
        txt(.499,y,label,10,INK)
        bar(.66,y-.009,.238,.018,PALE)
        bar(.66,y-.009,.238*k/417,.018,c)
        txt(.95,y,str(k),11,c,True,"right")
    txt(.06,.112,"417 / 417 independently recounted",12,TEAL,True)
    txt(.438,.112,"The largest disk radius was .008192. Every half-radius check also passed on the archive.",10)
    txt(.042,.032,"Normalized finite sums. The tested rectangle extends to real part 6. No zeros fell beyond the displayed crop. Marker size is illustrative.",9,GRAY)
    return finish()


def splits():
    w = load("worlds261.json")
    p = load("resolution261.json")["prices"]
    fig,txt,bar,finish = layout("ANALYTIC CHALLENGE","One set of readings, three ways to have two zeros",
        "Changing the signed weights at prime norm 4549 moves the roots in nearly perpendicular directions. All three waves fit one depth-27 tape.")
    txt(.042,.752,"A close-up around 0.75 + 10i",14,INK,True)
    a = axis(fig,[.055,.249,.374,.445])
    a.set_aspect("equal")
    a.set(xlim=(-10,10),ylim=(-10,10),xticks=[-8,-4,0,4,8],yticks=[-8,-4,0,4,8])
    a.set_xlabel("Real offset  /  thousandths",color=GRAY)
    a.set_ylabel("Imaginary offset  /  thousandths",color=GRAY)
    for r,c,m in zip(w["worlds"][1:],(TEAL,RED),("o","s"),strict=True):
        z = (np.array(r["reference"])/w["unit"]-[.75,10])*1000
        a.plot(*z.T,color=c,lw=1.25,ls="--")
        for x,y in z:
            a.add_patch(Circle((x,y),3,facecolor=c,alpha=.10,lw=0))
            a.add_patch(Circle((x,y),3,fill=False,edgecolor=c,lw=1.4))
        a.scatter(*z.T,s=56,marker=m,color=c,zorder=5)
    a.scatter([0],[0],s=85,marker="D",color=INK,edgecolor="white",zorder=6)
    for x,c,s in ((.052,TEAL,"+ shift   /   circles"),(.194,INK,"Double zero"),(.31,RED,"- shift   /   squares")):
        txt(x,.182,s,9,c,True)
    txt(.471,.752,"Why a precise answer can be impossible",14,INK,True)
    txt(.471,.693,"The shaded circles show where a .003 answer would be correct.",10)
    txt(.471,.648,"Every green root is more than .00784 from either orange root.",10)
    txt(.471,.603,"No choice of two locations works for both waves.",11,TEAL,True)
    bar(.471,.55,.485,.0018,PALE)
    txt(.471,.504,"Depth needed to guarantee both locations",13,INK,True)
    for x,s in ((.471,"Target radius"),(.803,"Necessary"),(.943,"Sufficient")):
        txt(x,.455,s,10,GRAY,True,"left" if x<.5 else "right")
    for i,r in enumerate(p[:5]):
        y=.41-.049*i
        txt(.471,y,format(float(F(r["h"])),".6f").rstrip("0"),11)
        txt(.803,y,str(r["lower"]),11,INK,True,"right")
        txt(.943,y,str(r["upper"]),11,TEAL,True,"right")
    txt(.059,.112,"The Compass reported five single zeros and one group of two.",12,TEAL,True)
    txt(.661,.112,"It could not determine the split inside that group.",10)
    txt(.042,.032,"Constructed finite waves. The depth bounds use bounded real errors, an isolated pair and a lower bound on the remaining factor. Each depth halves the error.",9,GRAY)
    return finish()


if __name__=="__main__":
    write = mode()
    save("MAP261.png",sky(),write)
    save("SPLIT261.png",splits(),write)
