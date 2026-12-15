"""Chart the measured cost of a forecast and the complex ambiguity of a shared tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot262.py --check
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
    text(.042,.951,"COMPASS     /     STUDY 262         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 262"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


def cluster():
    joint = load("coherent262.json")
    fan = load("fan262.json")
    mid, = load("centroid262.json")["groups"]
    f,txt,bar,finish = layout("COMPLEX ZEROS    /    CONSTRUCTED WAVES",
        "One set of readings can hide two different splits",
        "Two finite waves agree with the same 10,240 log magnitudes within the error budget. Only the weights of 139 prime pairs change.")
    txt(.042,.747,"Where the two zeros can lie",14,INK,True)
    txt(.042,.697,"\u25cf   Wave A",10,TEAL,True)
    txt(.150,.697,"\u25cf   Wave B",10,RED,True)
    txt(.259,.697,"Rings show the 0.003 target",10,GRAY)
    a = axis(f,[.083,.249,.311,.415])
    a.set_aspect("equal",adjustable="box")
    a.set_xlim(-10,10)
    a.set_ylim(-10,10)
    a.set_xticks([-10,-5,0,5,10])
    a.set_yticks([-10,-5,0,5,10])
    a.set_xlabel("Real offset   \u00d7 1,000",color=GRAY,labelpad=6)
    a.set_ylabel("Imaginary offset   \u00d7 1,000",color=GRAY,labelpad=7)
    points = []
    for k,color in enumerate((TEAL,RED)):
        xy = (np.array(joint["worlds"][k]["reference"])/joint["unit"]-[.75,10])*1000
        points.append(xy)
        a.plot(*xy.T,color=color,alpha=.55,lw=1.2)
        for t in xy:
            a.add_patch(Circle(t,3,facecolor=color+"12",edgecolor=color,lw=1.35))
            a.scatter(*t,color=color,s=48,zorder=4)
    _,u,v = min(((np.linalg.norm(x-y),x,y) for x in points[0] for y in points[1]),
                key=lambda p:p[0])
    a.plot(*np.array([u,v]).T,color=INK,ls="--",lw=1.5)
    a.scatter(0,0,marker="+",s=92,color=INK,zorder=5)
    txt(.455,.747,"How far can the midpoint move?",14,INK,True)
    txt(.455,.697,"Maximum separation across all admissible waves in the test",10,GRAY)
    s = fan["summary"]
    lower,upper = [s[k]*1e6/s["unit"] for k in ("witness","diameter")]
    b = axis(f,[.478,.486,.439,.172])
    b.set_xlim(0,107)
    b.set_ylim(-1,1.45)
    b.set_yticks([])
    b.set_xticks([0,20,40,60,80,100])
    b.plot([0,100],[0,0],color=PALE,lw=7,solid_capstyle="round")
    b.plot([lower,upper],[0,0],lw=10,color=GOLD,solid_capstyle="butt")
    for val,x,s,c in ((lower,40,f"At least {lower:.3f}",TEAL),
                       (upper,79,f"At most {upper:.3f}",INK)):
        b.annotate(s,(val,.14),(x,.97),ha="center",va="center",color=c,weight="bold",
                   arrowprops=dict(arrowstyle="-",color=c,lw=1))
    b.scatter(100,0,marker="x",s=70,lw=2.2,color=RED,zorder=5)
    txt(.455,.439,"Millionths of a unit",9,GRAY)
    txt(.916,.439,"\u00d7   Missed prediction",9,RED,True,"right")
    bar(.455,.404,.486,.0016,PALE)
    txt(.455,.357,"What one tape permits under the blind model",12,INK,True)
    txt(.455,.298,f"\u2264 {mid['midpoint']/1e9:.7f}",17,TEAL,True)
    txt(.605,.299,"error in the reported midpoint",11,INK)
    txt(.455,.233,f"\u2265 {joint['summary']['cross_lower']/2e12:.7f}",17,RED,True)
    txt(.605,.234,"worst-case error for individual locations",11,INK)
    txt(.058,.111,"The closest zeros from different waves are 0.00914 apart. No proposed pair can fit both waves to 0.003.",12,INK,True)
    txt(.042,.032,"Offsets from 0.75 + 10i. The upper bound on separation assumes known gain one and the specified 139 directions. The blind observer lacks those priors.",9,GRAY)
    return finish()


def archive():
    plans = load("scout262.json")["summary"]["targets"]
    result = load("fine262.json")["summary"]["targets"]
    grade = load("grade262.json")["summary"]
    fig,txt,bar,finish = layout("76 ARCHIVED WAVES    /    NO NEW BANDS",
        "What could the Compass promise before the finer readings?",
        "Each line counts locations certified within the stated complex radius. The independent reference contains 417 zeros across 76 waves.")
    txt(.042,.745,"Certified locations",14,INK,True)
    for x,name,c in ((.285,"Coarse reading",GRAY),(.479,"Forecast delivered",TEAL),(.701,"After full analysis",INK)):
        bar(x,.737,.012,.017,c)
        txt(x+.019,.746,name,10,c,True)
    for i,(p,r) in enumerate(zip(plans,result,strict=True)):
        need(p["later"]==r["delivered"]==r["forecasts"],"Forecast")
        y = .636-.235*i
        txt(.042,y,f"{p['h']/1e9:.3f}",17,INK,True)
        txt(.042,y-.045,"target radius",10,GRAY)
        for j,(v,c) in enumerate(((p["now"],GRAY),(p["later"],TEAL),(r["direct_map"],INK))):
            z = y+.043-.053*j
            bar(.177,z-.013,.542,.026,PALE)
            bar(.177,z-.013,.542*v/grade["final"],.026,c)
            txt(.177+.542*v/grade["final"]+.010,z,str(v),11,c,True)
        txt(.790,y+.04,f"{r['requested']} / 76",16,INK,True)
        txt(.790,y-.001,"waves refined",10,GRAY)
        txt(.790,y-.055,f"{grade['final']-r['direct_map']} uncertified",10,RED,True)
        bar(.042,y-.114,.913,.0018,PALE)
    txt(.042,.225,"All 389 forecasts at 0.003 held. A fresh search certified 26 more locations than the pilot promised.",12,TEAL,True)
    txt(.058,.112,"At 0.003 the policy saves 92,160 depth units (0.44%). At 0.001 every wave still needs refinement.",12,INK,True)
    txt(.042,.032,"Policy savings are simulated on the same archive. All finer readings were opened for grading. The 0.03 tolerance for prime weights is unchanged.",9,GRAY)
    return finish()


if __name__=="__main__":
    write = mode()
    save("PAIR262.png",cluster(),write)
    save("PILOT262.png",archive(),write)
