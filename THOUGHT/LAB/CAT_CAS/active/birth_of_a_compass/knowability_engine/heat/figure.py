"""Two linear heat readings and an independently checked rank loss.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from pathlib import Path
from io import BytesIO
from fractions import Fraction as Q
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

here = Path(__file__).resolve().parent
def load(name):
    return json.loads((here/(name+".json")).read_text())
obs = {r["key"]:list(map(Q,r["observed"])) for r in load("observed")}
ink,muted,teal,rust,slate = "#122842","#466075","#006d62","#b4461d","#cad7e4"
f=plt.figure(figsize=(14,7.7),facecolor="white")
def txt(x,y,s,size=12,c=ink,bold=False):
    f.text(x,y,s,fontsize=size,color=c,fontweight="bold" if bold else "normal",va="center")
def rect(x,y,w,h,c):
    f.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.0025,rounding_size=0.005",
                 facecolor=c,edgecolor="none",transform=f.transFigure,zorder=-1))

txt(.045,.939,"KNOWABILITY ENGINE    /    E12      +      FINITE GAS MEASUREMENTS",10.7,teal,True)
txt(.045,.86,"The first reading agrees exactly. The second reveals the mixture.",21.6,ink,True)
txt(.045,.795,"Each orange point is a blend of two fields. Its first heat sum matches the single field by construction. Both sums use the same coefficients.",11.5,muted)
for i,(key,check) in enumerate(zip(load("key"),load("audit"))):
    t = check["target"]
    group = key["truth"]
    x=.045+.475*i
    txt(x,.703,f"Field magnitude {t:,}",15,ink,True)
    one,two=obs[group["one"]],obs[group["two"]]
    assert one[0]==two[0]
    gap = float((two[1]/one[1]-1)*1000000)
    ax=f.add_axes([x+.087,.423,.315,.196])
    ax.set_xlim(-.10*gap,1.27*gap)
    ax.set_ylim(-.55,1.55)
    ax.axvline(0,color=slate,lw=1,zorder=0)
    ax.plot([0,gap],[0,0],color=slate,lw=2.3)
    ax.scatter([0,0],[1,0],s=100,color=teal,zorder=4)
    ax.scatter([0,gap],[1,0],s=[225,94],edgecolors=rust,
               facecolors=["none",rust],lw=[2,1],zorder=5)
    ax.text(.075*gap,1,"Same reading",fontsize=10,color=muted,va="center")
    ax.text(.5*gap,.17,f"+{gap:,.1f} ppm",ha="center",va="bottom",fontsize=11,color=rust,weight="bold")
    ax.set_yticks([1,0],["First sum","Second sum"])
    ax.spines[["top","left","right"]].set_visible(False)
    ax.spines["bottom"].set_color(slate)
    ax.tick_params(axis="both",length=0,pad=5,colors=muted)
    ax.set_xticks([0,gap/2,gap],[f"{a:,.0f}" for a in (0,gap/2,gap)])
    ax.set_xlabel("Deviation from the single field (ppm)",fontsize=10,color=muted,labelpad=6)
    txt(x,.316,"Exact calibration",11.6,ink,True)
    a=check["checks"]
    for j in range(a["dimension"]):
        rect(x+.036*j,.251,.025,.026,teal if j<a["rank"] else "#ffb391")
    txt(x+.366,.265,f"{a['rank']} / {a['dimension']}",11,ink,True)
    txt(x,.206,("All target contributions cancel exactly." if i==0 else "One direction is invisible through coefficient 128."),11.0,ink,True)
    txt(x,.162,("A tiny foreign contribution survives in exact arithmetic." if i==0 else "The forms first differ at 137. The reader abstained."),10.6,muted)
rect(.045,.047,.9,.058,"#edf3f7")
txt(.059,.076,"The full substitution is visible in both panels. Exact calibration matters when a smaller contribution could hide inside truncation error.",10.9,ink)
buf=BytesIO()
f.savefig(buf,format="png",dpi=140)
path=here/"heat.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as out:
        out.write(buf.getvalue())
elif sys.argv[1:] or path.read_bytes()!=buf.getvalue():
    raise ValueError("diagram mismatch")
