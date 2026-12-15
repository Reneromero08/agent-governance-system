"""Compare complex root certificates and two waves hidden by the same log samples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot263.py --check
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
    text(.042,.951,"COMPASS     /     STUDY 263         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 263"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


def archive():
    trial = load("check263.json")
    records = load("fine263.json")
    pilot = load("coarse263.json")
    f,txt,bar,finish = layout("76 NUMERICAL PICARD LEVELS    /    COMPLEX PLANE",
        "Two misses closed on the same measurements",
        "The primary test certified 417 of 417 zeros within 0.003. A tighter 0.001 target exposed two weak bounds near the left edge.")
    txt(.042,.747,"Where the fine reader looked",14,INK,True)
    txt(.042,.695,"417 fitted centers across all 76 finite waves",10,GRAY)
    a = axis(f,[.075,.254,.357,.39])
    pts = np.array([c["center"] for r in records["rows"] for c in r["cases"]])/1e6
    a.scatter(*pts.T,s=16,alpha=.68,edgecolors="none",color=TEAL)
    a.set_xlim(.4,6.05)
    a.set_ylim(.4,12.72)
    a.set_xlabel("Real part of s",fontsize=10,color=GRAY,labelpad=8)
    a.set_ylabel("Imaginary part of s",fontsize=10,color=GRAY,labelpad=7)
    a.set_xticks([.5,1,2,3,4,5,6],["0.5","1","2","3","4","5","6"])
    txt(.499,.747,"How much uncertainty remained",14,INK,True)
    txt(.499,.695,"Radius in millionths of one unit in the complex plane",10,GRAY)
    x,w = .622,.281
    for i,v in enumerate(trial["rows"]):
        c, = [p for p in records["rows"][v["slot"]]["cases"] if p["signed"]>1000]
        u,y = np.array(c["center"])/1e6
        a.scatter([u],[y],s=76,c=RED,edgecolors="white",linewidth=1.1,zorder=5)
        a.annotate("Level "+str(v["level"]),(u,y),(u+1.07,y+.94),fontsize=9,color=RED,
                   weight="bold",arrowprops=dict(arrowstyle="-",color=RED,lw=1.3),zorder=6,
                   bbox=dict(fc="white",ec="none",pad=1.5))
        t = .622-i*.225
        txt(.499,t,"Level "+str(v["level"]),11,INK,True)
        for j,(name,key,color) in enumerate([("Initial","old",RED),("Reweighted","unshifted",GRAY),
                                             ("With residual","tilted",TEAL)]):
            pos = t-.05*(1+j)
            txt(.499,pos,name,10,color,key=="tilted")
            width = v[key]/1800*w
            bar(x,pos-.011,width,.022,color)
            txt(x+width+.009,pos,f"{v[key]:,}",10,color,True)
    threshold = x+1000/1800*w
    for y in (.453,.228):
        bar(threshold,y,.0014,.157,GOLD)
    txt(threshold,.63,"1,000 target",9,GOLD,True,"center")
    p = pilot["summary"]
    txt(.058,.112,f"At 0.003, the signed pilot cut refinements from {p['old'][0]['upgrade']} to {p['signed'][0]['upgrade']} of 76 waves. Both 0.001 repairs needed zero extra readings.",12,INK,True)
    txt(.042,.032,"The repair followed the initial grade. All fine samples were opened for controls. These location targets are separate from 0.03 per prime weight.",9,GRAY)
    return finish()


def pair():
    t = load("challenge263.json")["arms"][0]
    q = load("jet263.json")["arms"][0]
    f,txt,bar,finish = layout("ANALYTIC CHALLENGE    /    UNKNOWN GAIN",
        "The same readings hide two different pairs of zeros",
        "Both waves fit all 384 original log readings. Just 308 of those readings limit how far their midpoints can separate.")
    txt(.042,.747,"Two possible waves",14,INK,True)
    txt(.042,.697,"\u25cf  Wave A",10,TEAL,True)
    txt(.137,.697,"\u25cf  Wave B",10,RED,True)
    txt(.231,.697,"Each ring has radius 0.003",10,GRAY)
    a = axis(f,[.073,.243,.304,.409])
    a.set_xlim(-10,10)
    a.set_ylim(-10,10)
    a.set_aspect("equal",adjustable="box")
    a.set_xticks([-10,-5,0,5,10])
    a.set_yticks([-10,-5,0,5,10])
    a.set_xlabel("Real offset  (\u00d7 0.001)",fontsize=10,color=GRAY)
    a.set_ylabel("Imaginary offset  (\u00d7 0.001)",fontsize=10,color=GRAY)
    for w,c in zip(t["witness"]["worlds"],(TEAL,RED),strict=True):
        v = (np.array(w["reference"])/1e12-np.array([.75,10]))*1000
        a.plot(*v.T,color=c,lw=1.7)
        for x,y in v:
            a.add_patch(Circle((x,y),3,facecolor=c,alpha=.08,edgecolor="none"))
            a.add_patch(Circle((x,y),3,fill=False,ec=c,lw=1.4))
            a.scatter([x],[y],s=44,c=c,zorder=5)
    txt(.444,.747,"How far apart could the midpoints be?",14,INK,True)
    txt(.444,.697,"Worst case across all compatible readings, in millionths",10,GRAY)
    start,end = .462,.898
    def pos(q):
        return start+(end-start)*q/117
    for j,(label,key) in enumerate([("Whole circle","old"),("Residues","plain"),("Residues + measured moments","jet")]):
        value = q["summary"][key]/1e6
        y = .625-.118*j
        c = GRAY if j<2 else TEAL
        txt(.444,y,label,10,c,True)
        bar(start,y-.054,end-start,.008,PALE)
        bar(start,y-.054,pos(value)-start,.008,c)
        txt(pos(value)+.01,y-.05,f"{value:.3f}",10,c,True)
    target = pos(load("jet263.json")["limit"]/1e6)
    floor = t["summary"]["floor"]/1e6
    for j in range(3):
        bar(target,.558-.118*j,.0014,.034,GOLD)
    txt(.444,.269,"Gold tick",10,GOLD,True)
    txt(.542,.269,"62.026 target for the diameter",10,GRAY)
    txt(.444,.219,f"The two waves force a diameter of at least {floor:.3f}.",11,INK,True)
    txt(.058,.112,"No single pair of 0.003 disks can cover both answers. Yet the midpoint diameter is pinned within 1.4%.",12,INK,True)
    txt(.042,.032,"Offsets from 0.75 + 10i. The baseline has a double zero. Only 139 outer prime directions and a constant log gain can vary in this test.",9,GRAY)
    return finish()


if __name__=="__main__":
    from jet263 import run
    from grade254 import check
    write = mode()
    cert = load("jet263.json")
    check(cert.pop("inputs"))
    need(run()==cert,"Residue comparison")
    save("ROOTS263.png",archive(),write)
    save("PAIR263.png",pair(),write)
