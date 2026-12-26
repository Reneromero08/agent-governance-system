"""Render the frozen menus and the pilot scale inferred from the measurement log.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from io import BytesIO
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

here = Path(__file__).resolve().parent
cases = json.loads((here/"cases.json").read_text())
challenge = json.loads((here/"challenge.json").read_text())
focus = next(g for g in challenge if g["name"]=="extended")
ink, muted, okay, accent, gray = "#102944","#435d73","#016b61","#b44720","#dfe8eb"
f = plt.figure(figsize=(14,7.6),facecolor="white")
def label(x,y,s,size=12,c=ink,weight="normal",ha="left"):
    f.text(x,y,s,fontsize=size,color=c,fontweight=weight,ha=ha,va="center")
def rect(x,y,w,h,c):
    f.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.002,rounding_size=0.006",
                 facecolor=c,edgecolor="none",transform=f.transFigure,zorder=-1))

label(.045,.94,"KNOWABILITY ENGINE     /     E11      +      INFINITE CLASS-CHARACTER SERIES",10.6,okay,"bold")
label(.045,.863,"Ten values agree. One adaptive choice exposes the difference.",23,ink,"bold")
label(.045,.799,"A single field and an equal mixture of two neighbors reproduce the same readings. Which observation should come next?",12,muted)
label(.045,.702,"1    Fixed measurements",15,ink,"bold")
label(.045,.652,"Can two neighboring fields match the middle field?",11,muted)
for i,t in enumerate((48823,179143)):
    label(.30+.122*i,.574,f"T = {t:,}",11,ink,"bold","center")
for j,(name,menu) in enumerate((("small","4 real values"),("mixed","8 values"),("extended","10 values + prime 2"))):
    y=.495-.098*j
    label(.045,y,menu,11.5,ink)
    for i,t in enumerate((48823,179143)):
        case=next(c for c in cases if (c["t"],c["name"])==(t,name))
        match=case["verdict"]=="certified"
        x=.30+.122*i
        rect(x-.057,y-.036,.114,.072,"#d6f3ed" if match else "#eef1f5")
        label(x,y,"Exact match" if match else "Excluded",10.4,okay if match else muted,"bold","center")
label(.045,.207,"Each cell allows its own mixture weights.",10.6,muted)
label(.045,.168,"Donor fields have magnitudes T \u2212 24 and T + 24.",10.6,muted)
label(.532,.702,"2    A reading sets the scale",15,ink,"bold")
runs=focus["verdicts"]
pilot=runs["two"]["five"]
j=pilot["max_j"]
label(.532,.652,f"The pilot gives U = {pilot['cap']:,}. The reader picks index {j}.",11,muted)
label(.532,.575,"Implied field magnitude  minus  179,143",11.2,ink,"bold")
ax=f.add_axes([.544,.318,.39,.205])
ax.set_xlim(-.004,.045)
ax.set_ylim(-.65,1.6)
ax.axvline(0,color=muted,ls="--",lw=1)
for kind,y,c,title in (("one",1,okay,"One field"),("two",0,accent,"Two fields")):
    a,b=runs[kind]["five"]["calls"][1:3]
    shift=focus["t"]*math.expm1(math.log(2)*((b[2]-a[2])/j/2**40-math.log2(focus["t"])))
    ax.plot(shift,y,"o",color=c,ms=11)
    ax.text(.004,y,title+"     "+("0" if kind=="one" else f"+{shift:.6f}"),
            color=c,weight="bold",fontsize=11,va="center")
ax.spines[["left","top","right"]].set_visible(False)
ax.spines["bottom"].set_color(gray)
ax.set_yticks([])
ax.set_xticks([0,.01,.02,.03,.04])
ax.tick_params(colors=muted,labelsize=10,length=3)
label(.532,.207,"One field requires an integer. The second interval",10.6,muted)
label(.532,.168,"misses it by over 0.0385, even after rounding.",10.6,muted)
rect(.045,.06,.903,.058,"#eef4f9")
label(.059,.089,"All four matches broke on the adaptive read. Prime 5 also separated all four pairs individually. Tiny contamination stayed unresolved.",10.6,ink)
buf=BytesIO()
f.savefig(buf,format="png",dpi=144)
path=here/"adaptive.png"
if not path.exists():
    with path.open("xb") as out:
        out.write(buf.getvalue())
if path.read_bytes()!=buf.getvalue():
    raise ValueError("figure mismatch")
