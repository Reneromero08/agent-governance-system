"""Show the eight-hit proof, the tilted complex projection and the cost of reuse.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot265.py --check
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
from matplotlib.patches import Rectangle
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
    text(.042,.951,"COMPASS     /     STUDY 265         +         "+section,10,TEAL,True)
    text(.042,.887,title,24,INK,True)
    text(.042,.832,subtitle,11,GRAY)
    bar(.042,.8,.916,.002,PALE)
    bar(.042,.07,.916,.083,TINT)
    def finish():
        data = BytesIO()
        fig.savefig(data,format="png",metadata={"Software":"Compass 265"})
        plt.close(fig)
        return data.getvalue()
    return fig,text,bar,finish


def example():
    from bare265 import vectors
    from judge265 import Frame,integer,mask
    from live265 import expand
    trial = load("meet265.json")["trials"][0]
    nodes = expand(trial["dag"])
    points = vectors(trial)
    table = integer(Frame())
    r,*children = nodes[84755]
    sets = [set(mask(table,points[i])) for i in [r]+[nodes[j][0] for j in children]]
    anchor = mask(table,points[nodes[-1][0]])
    need(anchor==[1,3,12,13,14,15,16,17],"First split")
    need(len(sets)==3 and not set.intersection(*sets) and len(set.union(*sets))==52,
         "Common time")
    return sets,anchor


def results():
    sets,anchor = example()
    a,b = load("swap265.json")["selected"]["trace"]
    summary = load("bare265.json")["summary"]
    d = load("direct265.json")["summary"]
    need(summary["depth"]==8 and d["correct"]==3 and a["next"]==5,"Summary")
    fig,t,bar,end = layout("COMPLEX ZEROS    /    01",
        "Eight visits are necessary. A schedule of 102 works.",
        "How many log magnitudes guarantee that compatible midpoints of two complex zeros are at most 0.000062025793 apart?")
    t(.043,.750,"Why one visit can leave several pairs unresolved",12,INK,True)
    t(.043,.705,"Color marks possible exceptions to identical readings.",10,GRAY)
    t(.043,.674,"The 52 times in this example are grouped by membership.",10,GRAY)
    x = .111
    for code in (1,3,2,6,4,5):
        members = [j for j in set.union(*sets) if sum(1<<i for i,s in enumerate(sets) if j in s)==code]
        w = len(members)*.00695
        t(x+w/2,.62,str(len(members)),10,GRAY,True,"center")
        for i,c in enumerate((TEAL,INK,GOLD)):
            y = .565-i*.053
            for j in range(len(members)):
                bar(x+j*.00695,y-.015,.00594,.031,c if code&(1<<i) else PALE)
        x += w+.007
    for i,c in enumerate((TEAL,INK,GOLD)):
        t(.044,.565-i*.053,"Pair "+str(i+1),10,c,True)
    t(.043,.394,"Any two rows overlap. No time occurs in all three.",11,INK,True)
    t(.043,.352,"Two visits are forced here. The same reasoning scales",10,GRAY)
    t(.043,.322,f"to {summary['pairs']} wave pairs in the full proof.",10,GRAY)
    t(.043,.261,"First split in the full proof",10,TEAL,True)
    t(.043,.227,"A reader must visit one of "+", ".join(map(str,anchor))+".",10,INK)
    t(.043,.196,"Every choice forces at least seven more distinct times.",10,INK)
    bar(.526,.196,.0012,.555,PALE)
    t(.558,.750,"A new direction saves one measurement",12,INK,True)
    t(.558,.705,"First-order radial limit, in millionths   /   102 fixed times",10,GRAY)
    ax = axis(fig,[.625,.375,.323,.268])
    x = np.linspace(1.4,3.55,2600)
    def curve(r):
        return np.minimum.reduce([t/1e6/np.abs(np.cos(np.pi*(x/180-int(k)/256)))
                                  for k,t in r["lines"].items()])
    y,v = curve(a),curve(b)
    ax.fill_between(x,y,v,color="#F9DBCC")
    ax.plot(x,y,color=RED,lw=2,ls="--")
    ax.plot(x,v,color=TEAL,lw=2.6)
    for z,c in ((v,TEAL),(y,RED)):
        j = int(np.argmax(z))
        ax.scatter(x[j],z[j],color=c,s=45,zorder=5,edgecolor="white")
    ax.set(xlim=(1.4,3.55),ylim=(30.676,30.698),xticks=[1.5,2,2.5,3,3.5],
           yticks=[30.68,30.685,30.69,30.695])
    ax.ticklabel_format(style="plain",useOffset=False)
    ax.set_xlabel("Direction from real axis (degrees)",color=GRAY,labelpad=7,fontsize=10)
    t(.95,.295,"Full diameter in millionths",9,GRAY,False,"right")
    for i,(lab,val,c) in enumerate((("Six price rows",a,RED),("Add the 3.516 degree row",b,TEAL))):
        t(.558,.254-i*.046,lab,10,c,True)
        t(.95,.254-i*.046,f"{val['upper']/1e6:.6f}",11,c,True,"right")
    t(.054,.124,"The exact minimum is open.",11,TEAL,True)
    t(.32,.124,"The diameter includes the higher-order correction. We cannot yet rule out eight visits.",10,INK)
    t(.054,.092,"Known double zero    /    139 variable prime weights    /    10,240 candidate times    /    unknown common log gain",9,GRAY)
    return end()


def message():
    d = load("decode265.json")
    a,b = [p["stats"] for p in d["trials"]]
    c = d["summary"]
    fig,t,bar,end = layout("COMMUNICATION    /    02",
        "Send the equations and solve them at the receiver",
        "The receiver reconstructs every price row from indices, checks its error and returns all six earlier answers bit for bit.")
    t(.043,.747,"Setup for the 102-time schedule",13,INK,True)
    t(.043,.703,"Bits, with each field padded to a whole byte",10,GRAY)
    left=.043
    scale=.415/b["legacy"]
    for y,mode,label in ((.565,"legacy","Send the full price vectors"),(.397,"setup","Send indices")):
        n=b[mode]
        t(left,y+.077,label,11,INK,True)
        t(.465,y+.077,f"{n:,}",12,INK,True,"right")
        bar(left,y,b["padded"][0]*scale,.05,INK)
        bar(left+b["padded"][0]*scale,y,(n-b["padded"][0])*scale,.05,TEAL)
    for x,col,s in ((.044,INK,"Time list"),(.185,TEAL,"Proof")):
        bar(x,.343,.012,.019,col)
        t(x+.020,.352,s,10,GRAY)
    t(.043,.281,f"{b['systems']} square systems",15,TEAL,True)
    t(.043,.235,"The decoder recovers the coefficients offline, then",10,GRAY)
    t(.043,.202,"checks the error over all 139 prime directions.",10,GRAY)
    bar(.51,.195,.001,.56,PALE)
    t(.548,.747,"When does 102 beat 103?",13,INK,True)
    t(.548,.703,"Cumulative bits saved by the shorter schedule",10,GRAY)
    ax = axis(fig,[.605,.398,.34,.237])
    xs = np.arange(1,7)
    y = (a["setup"]-b["setup"])+(a["repeat"]-b["repeat"])*xs
    ax.axhline(0,color=GRAY,lw=1)
    ax.bar(xs,y,color=[TEAL if k>0 else RED for k in y],width=.58)
    for k,z in zip(xs,y):
        ax.text(k,z+(12 if z>0 else -24),f"{z:+}",ha="center",
                color=TEAL if z>0 else RED,fontsize=10,weight="bold")
    ax.set(yticks=[-100,0,100,200],xticks=xs,ylim=(-115,292))
    ax.set_xlabel("Uses of each schedule",fontsize=10,color=GRAY,labelpad=6)
    t(.548,.273,f"Use {c['coded']['first']}",15,TEAL,True)
    t(.758,.273,f"Use {c['legacy']['first']}",15,INK,True)
    t(.548,.227,"with indices",10,GRAY)
    t(.758,.227,"with literal prices",10,GRAY)
    t(.054,.124,"A fixed exchange",11,TEAL,True)
    t(.235,.124,"The 102-time reader uses 9,152 bits on its first call and 6,520 bits on each later call.",10,INK)
    t(.054,.092,"Shared finite model and decoder    /    63 bits per measured value    /    81-bit answer    /    compute and sensors priced separately",9,GRAY)
    return end()


if __name__=="__main__":
    write = mode()
    for name,make in (("VISITS265.png",results),("COST265.png",message)):
        save(name,make(),write)
        print("Checked",name,flush=True)
