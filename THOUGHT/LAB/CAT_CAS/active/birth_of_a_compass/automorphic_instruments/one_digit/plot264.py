"""Show which projection succeeds and how adverse waves force observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot264.py --check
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
    text(.042,.951,"COMPASS     /     STUDY 264         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 264"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish



def angles():
    t = load("ablation264.json")
    a,b = t["trials"]
    plan = load("angle264.json")["selected"]
    k = plan["extra"][0][0]
    need(a["summary"]["best"]==k==3 and a["summary"]["passes"]==[3,4],"Peak")
    fig,txt,bar,end = layout("COMPLEX MIDPOINT    /    01",
        "Two directions cleared the threshold",
        "A new projection reuses the same log magnitudes. The Compass chose its angle before receiving the hidden columns.")
    txt(.043,.753,"One more direction, with the schedule fixed",13,INK,True)
    txt(.043,.712,"Certified diameter minus the limit, in billionths",10,GRAY)
    ax = axis(fig,[.080,.284,.487,.38])
    x = np.arange(-5,15)
    u = 180/256
    ax.axhspan(-20,0,color=TINT)
    ax.axhline(0,color=TEAL,lw=1.25)
    ax.axvline(0,color=GRAY,lw=.8,ls="--")
    for arm,c in ((b,RED),(a,INK)):
        vals = (np.array(arm["upper"])[x]-t["target"])/1000
        ax.plot(x*u,vals,color=c,lw=2,marker="o",markersize=4)
        ax.text(9.6,vals[-1]+7,str(arm["summary"]["sites"])+" sites",color=c,
                ha="right",fontsize=10,weight="bold")
    pts = np.array(a["summary"]["passes"])
    ax.scatter(pts*u,(np.array(a["upper"])[pts]-t["target"])/1000,
               s=56,zorder=5,facecolor=TEAL,edgecolor="white")
    ax.text(8.7,-13,"passes",fontsize=9,color=TEAL,ha="right",weight="bold")
    ax.set(xlim=(-3.7,10.4),ylim=(-18,144),xticks=range(-2,11,2),yticks=range(0,141,35))
    ax.set_xlabel("Angle from the real axis (degrees)",color=GRAY,labelpad=9,fontsize=10)
    txt(.08,.187,"Detail of the 256 tested lines. Dots mark separate certificates.",9,GRAY)
    txt(.625,.753,"103 sites",13,INK,True)
    txt(.626,.706,"Extra line",10,GRAY,True)
    txt(.949,.706,"Diameter in millionths",10,GRAY,True,"right")
    for i,(label,val,c) in enumerate([("None",a["original"],GRAY),
        ("Real axis",a["upper"][0],RED),("2.109\u00b0   chosen",a["upper"][k],TEAL),
        ("2.813\u00b0",a["upper"][4],TEAL),("Limit",t["target"],INK)]):
        y = .647-i*.06
        bar(.625,y+.03,.325,.0016,PALE)
        txt(.626,y,label,11,c,i in (2,4))
        txt(.949,y,f"{val/1e6:.6f}",11,c,i in (2,4),"right")
    txt(.625,.322,"2 / 256",18,TEAL,True)
    txt(.802,.322,"0 / 256",18,RED,True)
    txt(.625,.276,"pass at 103 sites",10,GRAY)
    txt(.802,.276,"pass at 102 sites",10,GRAY)
    txt(.625,.208,"The 102-site result applies to one schedule",10,GRAY)
    txt(.625,.182,"and one added line at a time.",10,GRAY)
    txt(.054,.124,"Why tilt the bound?",11,TEAL,True)
    txt(.226,.124,"The old polygon extended furthest just above the real axis. A new bound there clips the loose corner.",10,INK)
    txt(.054,.091,"Known double-zero family  /  139 variable prime weights  /  10,240 candidate times  /  unknown constant gain",9,GRAY)
    return end()

def visits():
    a = load("angle264.json")["selected"]
    w = load("wall264.json")
    c = load("cover264.json")
    s = load("six264.json")["summary"]
    need(s["confirmed"] and s["defeated"],"All sites checked")
    d = load("direct264.json")["summary"]
    need(c["summary"]["lower"]==5,"Tree")
    fig,txt,bar,end = layout("SAMPLING    /    02",
        "103 selected times beat the first 128",
        "The first 128 times can hide a pair of waves. A scattered schedule of 103 controls the diameter for every compatible column.")
    txt(.044,.756,"Which times are read?",13,INK,True)
    txt(.95,.756,"All 10,240 candidate times",10,GRAY,False,"right")
    ax = axis(fig,[.197,.585,.738,.146])
    ax.set(xlim=(-90,10330),ylim=(-.5,1.5),yticks=[])
    ax.set_xticks([0,2048,4096,6144,8192,10239])
    ax.set_xticklabels(["0","2,048","4,096","6,144","8,192","10,239"])
    for y,arr,color in ((1,range(128),RED),(0,a["ids"],TEAL)):
        ax.vlines(arr,y-.31,y+.31,color=color,lw=1.15)
    txt(.044,.694,"128 consecutive",11,RED,True)
    txt(.044,.62,"103 selected",11,TEAL,True)
    bar(.043,.505,.913,.002,PALE)
    txt(.044,.463,"Midpoint diameter",13,INK,True)
    txt(.044,.423,"In millionths, for the schedules above",10,GRAY)
    for y,amount,word,c0 in [(.362,w["controls"][0]["direct"]["lower"],"or more, two hidden waves",RED),
                            (.304,load("angle264.json")["target"],"required maximum",GRAY),
                            (.246,a["upper"],"or less, all compatible waves",TEAL)]:
        txt(.044,y,f"{amount/1e6:.6f}",14,c0,True)
        txt(.182,y,word,10,c0)
    txt(.044,.19,f"Point checks passed on {d['correct']} columns, including a gain shift.",10,GRAY)
    txt(.522,.463,"What forces at least six visits?",13,INK,True)
    txt(.522,.423,"Every pair can agree outside its own set of times.",10,GRAY)
    txt(.522,.368,f"1   All {s['direct']} pairs pass both checks on the separation.",10,INK,True)
    txt(.522,.314,f"2   No five visits hit all {s['unique']} distinct sets. Six can.",10,INK,True)
    txt(.551,.274,"A hit alone gives no guarantee of separation.",10,GRAY)
    txt(.522,.221,"3   A new pair defeats those same six visits.",10,RED,True)
    txt(.551,.184,f"Its midpoints differ by at least {s['counter']/1e6:.3f} millionths.",10,GRAY)
    txt(.055,.122,"6 to 103 visits",11,TEAL,True)
    txt(.19,.122,"Six are necessary. The best verified design uses 103. The true minimum remains open.",11,INK)
    txt(.055,.09,"Deterministic guarantees on the known double-zero family. Pair separation bounds diameter. Point error is a different task.",10,GRAY)
    return end()


if __name__=="__main__":
    from grade254 import check
    write = mode()
    for name in ("cover","angle","ablation","wall","tree","direct","six"):
        check(load(name+"264.json")["inputs"])
    save("TILT264.png",angles(),write)
    save("TIMES264.png",visits(),write)
