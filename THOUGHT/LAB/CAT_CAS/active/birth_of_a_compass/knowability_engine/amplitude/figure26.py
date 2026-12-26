"""The second field's attainable questions and its pre-measurement guarantees.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from io import BytesIO
import sys
from math import log2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from base26 import U,EPS,HERE,read,need

ink="#152d45"
slate="#46617a"
teal="#007665"
orange="#bb461c"
purple="#744298"
soft="#eaf2f6"
f=plt.figure(figsize=(14.5,9.25),facecolor="white")


def txt(x,y,s,size=11,c=ink,b=False,align="left"):
    f.text(x,y,s,va="center",ha=align,fontsize=size,color=c,weight="bold" if b else "normal")


def box(x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,fc=c,ec="none",transform=f.transFigure,zorder=-1))


def axes(pos):
    a=f.add_axes(pos)
    a.set_axisbelow(True)
    a.grid(color="#deebf1",lw=.8)
    a.tick_params(axis="both",labelsize=10,colors=slate,length=0,pad=7)
    for s in a.spines.values():
        s.set_visible(False)
    return a


s=read("scores")["panels"][1]
a=read("design")["panels"][1]["designs"][1]
i,j=s["pair"]
col=s["ledger"][6]
need(s["d"]==6151 and col["prime"]==2000539,"field binding")
x=s["first"][i][0]/U
y1,y2=[col["truth"][k][0]/U for k in (i,j)]
xs=np.array([v/U for v,e in s["knots"]])
ys=2*xs**2-1
l,h=[v/U for v,e in s["other_if_first_exact"]["ends"]]
txt(.055,.948,"PRIMON     /     THE GEOMETRY OF KNOWABILITY                                        E26     /     DISCRIMINANT  \u22126,151",10,teal,True)
txt(.055,.890,"What remains hidden after one exact prime answer?",21,ink,True)
txt(.055,.836,"A blend of 29 class characters has 28 free weights. Knowing the first coefficient still leaves nearly the full range of the next question.",11.4,slate)
txt(.055,.758,"01    Same mean, different second moment",14,ink,True)
txt(.556,.758,"02    How five scales change the error bound",14,ink,True)
txt(.055,.718,"Each dot is one mode. The shaded region contains all blends.",10.3,slate)
txt(.556,.718,"All scales reuse the same complex readings at 36-bit precision.",10.3,slate)
left=axes([.105,.285,.350,.38])
left.fill(xs,ys,fc="#e7f3f3",ec=teal,lw=1.1,zorder=1)
left.scatter(xs,ys,s=18,c=teal,zorder=4)
left.plot([x,x],[l,h],lw=2.5,color=purple,zorder=3)
left.scatter([x,x],[y1,y2],s=70,c=purple,zorder=5,edgecolor="white")
left.set(xlim=(-1.05,1.05),ylim=(-1.08,1.08))
ticks=[-1,-.5,0,.5,1]
left.set_xticks(ticks)
left.set_yticks(ticks)
left.set_xlabel("Normalized coefficient at 2",labelpad=10,color=ink,fontsize=11)
left.set_ylabel("Normalized response at 2,000,539",labelpad=8,color=ink,fontsize=11)
left.text(x+.062,y2-.016,f"{y2:+.4f}",fontsize=11,color=purple,weight="bold",va="center")
left.text(x+.062,y1+.13,f"{y1:+.4f}",fontsize=11,color=purple,weight="bold",va="center")
left.text(x+.045,.165,"Identical first\ncoefficient",fontsize=10,color=purple,va="center")
left.text(x+.045,-.134,f"{x:+.5f}",fontsize=12,color=purple,weight="bold")
right=axes([.596,.285,.344,.38])
curve=np.array(a["curve"],dtype=float)/EPS
right.set_yscale("log")
right.set_ylim(.001,1e6)
right.set_xlim(34,74)
right.set_xticks([35,40,45,50,55,60,65,70])
right.set_yticks([.001,.01,.1,1,10,100,1000,10000,100000,1000000])
right.set_yticklabels(["0.001","0.01","0.1","1","10","100","1k","10k","100k","1M"])
right.axhspan(.001,1,color="#e5f6ef",zorder=0)
right.axhline(1,lw=1.2,ls="--",color=slate)
for r,c in [(1,orange),(2,ink),(5,teal)]:
    right.plot(np.arange(len(curve))+1,curve[:,r-1],color=c,lw=2.4)
k=a["chosen"]["J"]
right.scatter([k+1],[curve[k,4]],s=72,edgecolor="white",color=teal,zorder=4)
right.annotate("48 readings",xy=(k+1,curve[k,4]),xytext=(35,.018),color=teal,
               arrowprops=dict(arrowstyle="->",color=teal),fontsize=10,weight="bold")
for v,y,c in [("1 scale",44,orange),("2 scales",.15,ink),("5 scales",.022,teal)]:
    right.text(72.8,y,v,ha="right",fontsize=10.6,weight="bold",color=c)
right.set_xlabel("Number of complex readings",fontsize=11,color=ink,labelpad=10)
right.set_ylabel("Bound divided by allowed error",fontsize=11,color=ink,labelpad=9)
box(.055,.045,.888,.130,soft)
txt(.073,.140,f'{s["other_if_first_exact"]["intervals"]:,} answer intervals remain at prime 2,000,539',12,ink,True)
txt(.073,.102,"Prime 2,000,539 copies the first coefficient at discriminant \u22124,111. Here it measures a second moment. Both relations were fixed before grading.",10.4,ink)
txt(.073,.068,r"Tolerance $\pm 2^{-16}$. Right panel shows the best preflight guarantee within each design size. A value below 1 fits the budget. The one-scale estimates also passed in hindsight.",9.4,slate)
buf=BytesIO()
f.savefig(buf,dpi=132,format="png",metadata={"Software":"E26"})
out=HERE/"amplitude.png"
if sys.argv[1:]==["--record"]:
    with out.open("xb") as f0:
        f0.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and out.read_bytes()==buf.getvalue(),"image drift")
print("figure verified")
