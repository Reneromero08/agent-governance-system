"""Compare marginal and joint error guarantees on the same complex wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plane259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import sin
from io import BytesIO
import numpy as np
from matplotlib.ticker import FixedLocator,FixedFormatter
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
        fig.savefig(data,format="png",metadata={"Software":"Compass 259"})
        plt.close(fig)
        return data.getvalue()
    return fig,t,rect,rule,finish


def axis(fig,box):
    ax = fig.add_axes(box)
    ax.tick_params(axis="both",labelsize=9,colors=GRAY,length=0,pad=7)
    for k in ax.spines:
        ax.spines[k].set_visible(False)
    ax.grid(True,color=PALE,lw=.7)
    ax.set_axisbelow(True)
    return ax


def draw():
    fig,t,rect,rule,finish = page()
    envelope = load("joint259.json")
    verify = load("jointcheck259.json")
    tapes = load("phase259.json")
    counts = load("compare259.json")["rows"]["1/2"]
    points = tapes["answers"]["0"]["records"]
    u = envelope["unit"]
    row = envelope["rows"]["1/2"]
    old = row["marginal"]/u
    new = row["joint"]/u
    other = verify["independent"]/verify["unit"]
    t(.045,.949,"COMPASS    /    259       +       COMPLEX WAVE     \u00b7     FINITE GAUSSIAN MODEL",10,TEAL,True)
    t(.045,.881,"One noisy packet constrains the whole wave",24,INK,True)
    t(.045,.823,"10,240 real log magnitudes at \u03c3 = 7, depth 27. The same data now guarantee the normalized complex value to .03 for every \u03c3 \u2265 \u00bd.",11,GRAY)
    rule(.782)
    t(.045,.729,"01    Worst-case error at \u03c3 = \u00bd",13,INK,True)
    t(.561,.729,"02    Which phase angles can we trust?",13,INK,True)
    t(.045,.676,"Smaller is better. The dotted line marks the .03 limit.",10,GRAY)
    q = axis(fig,[.606,.302,.306,.347])
    q.set_xlim(-3.6,3.6)
    q.set_ylim(-3.6,3.6)
    q.set_aspect("equal",adjustable="box")
    q.set_xticks([-3,-2,-1,0,1,2,3])
    q.set_yticks([-3,-2,-1,0,1,2,3])
    q.axhline(0,color=GRAY,lw=.63)
    q.axvline(0,color=GRAY,lw=.63)
    R = [(r+1/tapes["ticks"])/sin(.03) for r in (old,new)]
    for r,line,fill in zip(R,[GOLD,RED],["#FCF4E5","#F7DAD1"]):
        q.add_patch(plt.Circle((0,0),r,fc=fill,ec=line,lw=1.25,zorder=1,ls="--"))
    for s,tm,i,x,y,_,ok in points:
        if s!="1/2":
            continue
        a,b = x/tapes["ticks"],y/tapes["ticks"]
        dist = abs(complex(a,b))
        need(ok==(dist>R[0]),"Original angle")
        color,mark = (GRAY,"o") if ok else (TEAL,"D") if dist>R[1] else (RED,"x")
        q.scatter(a,b,s=37,marker=mark,color=color,zorder=5)
    q.set_xlabel("Real part of F",fontsize=10,color=GRAY,labelpad=6)
    q.set_ylabel("Imaginary part of F",fontsize=10,color=GRAY,labelpad=4)
    t(.565,.677,"\u25cf  Already safe",9.3,GRAY,True)
    t(.694,.677,"\u25c6  Newly safe",9.3,TEAL,True)
    t(.822,.677,"\u00d7  Still uncertain",9.3,RED,True)
    width = .399/.08
    for i,(name,value,col) in enumerate((("Separate worst cases for 620 coefficients",old,GRAY),
              ("One shared disturbance",new,TEAL),("Independent integer check",other,GOLD))):
        y = .578-i*.126
        t(.045,y,name,10.35,INK,True)
        t(.505,y,f"{value:.5f}",11,col,True,"right")
        rect(.045,y-.067,.399,.036,PALE)
        rect(.045,y-.067,width*value,.036,col)
        fig.add_artist(plt.Line2D([.045+width*.03]*2,[y-.079,y-.018],ls=(0,(1.5,2.3)),lw=1.4,
                                   color=INK,transform=fig.transFigure))
    t(.045,.207,"0",9,GRAY)
    t(.045+width*.03,.207,".03",9.5,INK,True,"center")
    t(.444,.207,".08",9,GRAY,False,"right")
    t(.561,.204,f"At \u00bd, the uncertain radius falls from {R[0]:.3f} to {R[1]:.3f}.",10,INK,True)
    t(.561,.169,"Zoom on clean forecasts near zero. The disks refer to .03 radians.",9.3,GRAY)
    rule(.136)
    m = verify["retrospective"]["1/2"]
    t(.045,.092,f"Same predictions at \u00bd     /     {counts['phase']} \u2192 {m['angles']} of {m['values']} angles released under the revised rule. All released angles passed.",11,TEAL,True)
    t(.045,.046,"Retrospective comparison on finite products, with four signed attacks and one clean control. The bound does not cover the infinite L-function.",9.25,GRAY)
    return finish()


if __name__=="__main__":
    save("JOINT259.png",draw(),mode())
