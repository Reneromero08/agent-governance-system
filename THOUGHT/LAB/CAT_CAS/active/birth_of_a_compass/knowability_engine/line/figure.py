"""Head-to-tail phase diagrams from the certified E10 solution.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
import json
import cmath
import math
from io import BytesIO
from pathlib import Path
import sys
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

here = Path(__file__).resolve().parent
bank = json.loads((here/"columns.json").read_text())
result = json.loads((here/"cases.json").read_text())
a = dict(zip(result["joint"]["basis"], result["joint"]["amplitudes"]))
ink, slate, teal, rust, gray = "#122b46", "#476076", "#007e78", "#c05020", "#d0dbe4"
plt.rcParams.update({"text.color":ink, "font.family":"DejaVu Sans", "font.size":11})
f = plt.figure(figsize=(14.5, 7), facecolor="white")
def label(x, y, text, size=11, color=ink, weight="normal", align="left"):
    f.text(x, y, text, fontsize=size, color=color, weight=weight, ha=align)
label(.045,.923,"KNOWABILITY ENGINE     /     E10     /     COMPLEX MEASUREMENTS",11,teal,"bold")
label(.045,.842,"Two fields can sound exactly like one",25,ink,"bold")
label(.045,.781,"At three heights the arrows land on the same point. A fourth reading separates the signals without changing any weights.",12,slate)
for j,(col,txt) in enumerate([(ink,"Target   \u221218,199"),(teal,"First contribution   \u22128,599"),(rust,"Second contribution   \u221242,223")]):
    x = [.045,.285,.57][j]
    f.add_artist(FancyArrowPatch((x,.705),(x+.036,.705), transform=f.transFigure,
                 arrowstyle="-|>", color=col, lw=2.8, mutation_scale=14))
    label(x+.043,.697,txt,11,col,"bold")

boxes = [(-.57,.10,-.42,.25),(-.375,.135,-.108,.402),
         (-.11,.315,-.24,.185),(-1.01,2.85,-2.72,1.14)]
for k,(t,box) in enumerate(zip((1.25,2.5,5.,3.75),boxes),1):
    x = .041+(k-1)*.239
    ax = f.add_axes([x,.233,.202,.401])
    left,right,low,high = box
    ax.set(xlim=(left,right),ylim=(low,high),xticks=[],yticks=[])
    ax.set_aspect("equal")
    ax.set_facecolor("#f5f8fa" if k<4 else "#fff6ef")
    ax.spines[:].set_visible(False)
    ax.axhline(0,color=gray,lw=1)
    ax.axvline(0,color=gray,lw=1)
    ax.text(.965,-low/(high-low)+.028,"Re",ha="right",transform=ax.transAxes,color=slate,fontsize=9)
    ax.text(-left/(right-left)+.025,.966,"Im",va="top",transform=ax.transAxes,color=slate,fontsize=9)
    i, vals = 0, []
    for field in bank["fields"]:
        r = math.fsum(a.get(i+h,0)*w[k]/bank["unit"] for h,w in enumerate(field["encoded"]))
        phase = float(mp.arg(mp.gamma(.5+1j*t)))+t*math.log(math.sqrt(field["d"])/(2*math.pi))
        vals.append(r*cmath.exp(-1j*phase)/(1 if i==0 else 2))
        i += field["modes"]
    target, first, second = vals
    rival = first+second
    for key,v in [("target",target),("foreign",rival)]:
        u,w = result["joint_test"][key][1+2*k:3+2*k]
        if abs(v-complex(u,w)/2**36)>1.e-10:
            raise ValueError("phase diagram drift")
    def arrow(z,w,col):
        ax.add_patch(FancyArrowPatch((z.real,z.imag),(w.real,w.imag),arrowstyle="-|>",
                     mutation_scale=15,color=col,lw=2.6,shrinkA=0,shrinkB=4,zorder=3))
    arrow(0j,target,ink)
    arrow(0j,first,teal)
    arrow(first,rival,rust)
    ax.scatter([0],[0],s=28,c=slate,zorder=5)
    ax.scatter([target.real],[target.imag],s=100,c=ink,zorder=5,edgecolor="white",linewidth=1)
    if k==4:
        ax.scatter([rival.real],[rival.imag],s=100,c=rust,zorder=5,edgecolor="white",linewidth=1)
        ax.plot([rival.real,target.real],[rival.imag,target.imag],color=slate,lw=1,ls="--")
    label(x+.101,.178,f"t = {t:g}",13,ink,"bold","center")
    delta = abs(rival-target)
    label(x+.101,.129,"Exact match" if k<4 else f"Held out    /    gap {delta:.3f}",11,
          teal if k<4 else rust,"bold","center")
label(.045,.047,"Each panel has its own scale. Both signals also agree at the center and at prime 2. The predicted prime 18,199 separates them by exactly 1.",10.4,slate)
buf=BytesIO()
f.savefig(buf,format="png",dpi=145)
path=here/"phase.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as fp:
        fp.write(buf.getvalue())
elif sys.argv[1:] or path.read_bytes()!=buf.getvalue():
    raise ValueError("figure mismatch")
