"""Draw the price of the two gas repairs and the remaining two-site obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from band218 import check, options, require
from figure_shift212 import PAPER, INK, QUIET, LINE, TEAL, BRICK
from reach218 import read
from shift212 import P

OUT = Path(__file__).with_name("BAND218.png")


def render():
    answers = check("evaluation.json")["rows"]
    measured = check("weights.json")["rows"]
    f = check("reach.json")["rows"]
    q = check("questions.json")["rows"]
    data = read()
    fig = plt.figure(figsize=(12,8.05),dpi=150,facecolor=PAPER)
    def title(y,t,**opts):
        fig.text(.06,y,t,ha="left",color=opts.pop("color",INK),**opts)
    title(.938,"Two gas repairs move an accurate weight out of range",size=20,weight="bold")
    title(.894,"Band 218\u2013220    /    Earlier weights held fixed    /    One free weight per product",size=11.5,color=QUIET)
    def axis(y,xlim,ticks,fmt,labs):
        a = fig.add_axes([.218,y,.72,.116],facecolor=PAPER)
        a.set(xlim=xlim,ylim=(-.43,1.43),xticks=ticks,yticks=[1,0],yticklabels=labs)
        a.xaxis.set_major_formatter(FormatStrFormatter(fmt))
        a.spines[:].set_visible(False)
        a.tick_params(axis="x",length=0,labelcolor=QUIET,labelsize=10,pad=2)
        a.tick_params(axis="y",length=0,labelcolor=INK,labelsize=11,pad=14)
        a.grid(axis="x",color=LINE,lw=.75)
        for k in (0,1):
            a.axhline(k,color=LINE,lw=1)
        return a
    def bar(a,l,r,k,color):
        a.plot([l,r],[k,k],color=color,lw=10,solid_capstyle="butt",alpha=.83,zorder=2)
    for idx,(i,k,y,limits,ticks) in enumerate([
          (27,139,.672,(-.94,-.64),[-.94,-.89,-.84,-.79,-.74,-.69,-.64]),
          (28,157,.408,(0,2.01),[0,.25,.50,.75,1,1.25,1.5,1.75,2.0])]):
        v = answers[i]
        require(v["chosen"]==k and v["intervention"]["passes"] and not v["intervention"]["joint"],"Outcome")
        lower,upper = map(Q,v["menu"][str(k)]["answer"]["inner"]["bounds"])
        ref = list(map(Q,measured[i]["values"][str(k)]))
        l,h = max(ref)-Q(3,100),min(ref)+Q(3,100)
        x = Q(data[i][0]["fit"]["weights"][P.index(k)])
        z = Q(f[i]["menu"][str(k)]["value"])
        require((upper<l or h<lower) and lower<=z<=upper and l<=x<=h,"Intervals")
        title(y+.151,f"{'AB'[idx]}     Packet {i}    /    Weight at {k}",size=13,weight="bold")
        a = axis(y,limits,ticks,"%.2f",["Accurate weight","Gas passes"])
        bar(a,float(l),float(h),1,TEAL)
        bar(a,float(lower),float(upper),0,BRICK)
        for value,level,marker,label in [(x,1,"o","fit"),(z,0,"D","repair")]:
            a.scatter([float(value)],[level],s=57,color=INK,edgecolor=PAPER,lw=1.1,marker=marker,zorder=4)
            a.text(float(value)+.014*(limits[1]-limits[0]),level+.21,label+"  "+f"{float(value):.5f}",
                   color=INK,ha="left",size=10,va="bottom")
    rec, = [t for t in q if t["packet"]==12 and t["p"]==163]
    obs = rec["actual"]
    require(obs["certificate"]["kind"]=="pair" and [n%7 for n in obs["certificate"]["j"]]==[3,6],
            "Different active sites")
    left,right = map(Q,obs["outer"]["bounds"])
    require(left>right,"Overlapping intervals")
    title(.298,"C     Packet 12    /    At 163 two readings demand incompatible weights",size=13,weight="bold")
    a = axis(.136,(1.7898,1.8042),[1.79+.002*j for j in range(8)],"%.3f",["t = 5 requires","t = 100 requires"])
    a.axvspan(float(right),float(left),color=LINE,alpha=.63)
    bar(a,float(left),1.8042,1,INK)
    bar(a,1.7898,float(right),0,INK)
    a.text(float(left)+.0002,1.21,f"above {int(left*10**6)/10**6:.6f}",color=INK,size=10)
    a.text(float(right)-.0002,.21,f"below {-((-right*10**6)//1)/10**6:.6f}",color=INK,size=10,ha="right")
    a.text(float((left+right)/2),.5,"gap",ha="center",va="center",color=BRICK,size=11,weight="bold")
    title(.051,"Each axis shows the free prime weight. Accuracy requires error at most 0.03 against every reference.",size=10.5,color=QUIET)
    title(.022,"Gas passes require all seven errors below 10 ppm on both meshes. Panel C zooms in on two necessary bounds.",size=10.5,color=QUIET)
    buf = BytesIO()
    fig.savefig(buf,format="png",metadata={"Software":"Compass"})
    plt.close(fig)
    return buf.getvalue()


if __name__=="__main__":
    args = options(__doc__)
    image = render()
    if args.write:
        with OUT.open("xb") as stream:
            stream.write(image)
    require(image==OUT.read_bytes(),"Figure drift")
