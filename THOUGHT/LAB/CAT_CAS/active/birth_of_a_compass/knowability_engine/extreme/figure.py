"""Draw the measured collision and the two distinct costs of the bank.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from io import BytesIO
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

here = Path(__file__).resolve().parent


def load(name):
    return json.loads((here/(name+".json")).read_text())


rows = load("bank")["rows"]
r = next(x for x in rows if x["d"] == 8231)
trial = next(x for x in load("audit")["results"] if x["target"]==8231 and x["case"]=="half")
data = load("independent")["controls"]
ink, teal, rust, muted, bg = "#102949","#006f68","#b13d1e","#4f6174","#eff4f7"
f=plt.figure(figsize=(14.4,8.4),facecolor="white")


def label(x,y,text,size=11,c=ink,bold=False,align="left"):
    f.text(x,y,text,fontsize=size,color=c,fontweight="bold" if bold else "normal",
           ha=align,va="center")


def rect(x,y,w,h,color):
    f.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.002,rounding_size=0.004",
                 facecolor=color,edgecolor="none",transform=f.transFigure,zorder=-1))


label(.045,.946,"KNOWABILITY ENGINE      /      E13        +        ARITHMETIC OF PRIME READINGS",10.6,teal,True)
label(.045,.878,"A shared maximum makes a foreign wave visible",24,ink,True)
label(.045,.818,"Each test uses the ordinary coefficient at a prime. A positive mixture can reach 2 only if every contributor reaches 2.",13,muted)
label(.045,.733,"01    A rival passes the first check",15,ink,True)
label(.045,.681,"Field -8,231",11.3,teal,True)
label(.157,.681,"Field -12,583",11.3,rust,True)
label(.28,.681,"Half from each",11.3,ink,True)
ax=f.add_axes([.077,.388,.464,.235])
xs=list(range(1,9))
donor = trial["donor_replies"]
for j, v in enumerate(donor,1):
    ax.plot([j,j],[v,2],color="#bdcbd3",lw=1.8,zorder=1)
for series,col,s in [([2]*8,teal,154), (donor,rust,75),([(v+2)/2 for v in donor],ink,29)]:
    ax.scatter(xs,series,s=s,c=col,edgecolors="white",linewidths=.7,zorder=3)
ax.set_xticks(xs, [f"{p:,}" for p in r["code"]],fontsize=9.2)
ax.set_yticks([-1,0,1,2])
ax.set(ylim=(-1.35,2.4),xlim=(.49,8.51))
ax.set_axisbelow(True)
ax.grid(axis="y",color="#dae4eb",lw=.85)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.tick_params(length=0,pad=6,colors=muted)
label(.045,.301,"Foreign fields still possible by splitting alone",11,ink,True)
for i,k in enumerate(r["left"]):
    x=.077+(i+.5)/8*.464
    rect(x-.024,.225,.048,.044,teal if k==0 else bg)
    label(x,.247,f"{k:,}",11,"white" if k==0 else ink,True,"center")
label(.045,.181,"At prime 170,179 the half mixture falls from 2 to 1.",11,muted)
label(.596,.733,"02    Two costs move apart",15,ink,True)
label(.596,.68,"All 2,490 fields   /   exact ordered exclusions",10.7,muted)
for y,title,key in [(.598,"Instructions across the field catalogue","length"),
                     (.367,"Distinct primes for the entire catalogue","addresses")]:
    label(.596,y,title,11.3,ink,True)
    mx=max(r0[key] for r0 in data.values())
    for j,(s,txt,c) in enumerate([("code","Greedy",teal),("natural","Ascending",muted)]):
        val=data[s][key]
        yy=y-.064-.064*j
        label(.596,yy,txt,10.6,c)
        rect(.688,yy-.014,.197,.028,bg)
        rect(.688,yy-.014,.197*val/mx,.028,c)
        label(.951,yy,f"{val:,}",11,ink,True,"right")
label(.596,.181,"Fewer checks per field can mean less reuse.",11,muted)
rect(.045,.046,.906,.071,bg)
label(.058,.081,"Checking a named field took 7 to 9 primes. Finding the answer without a field label took 213 to 565 distinct reads on eight packets.",11.4,ink,True)
buf=BytesIO()
f.savefig(buf,format="png",dpi=125)
path=here/"peak.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as out:
        out.write(buf.getvalue())
elif sys.argv[1:] or path.read_bytes()!=buf.getvalue():
    raise ValueError("diagram mismatch")
