"""Show all measured phases and the frozen fit/check residuals.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
x = json.loads((HERE/"observations.json").read_text())["cases"]
truth = json.loads((HERE/"results.json").read_text())["grades"]
ok = np.array([row["relation"] for row in truth])
assert len(x) == len(truth) == 200
navy, teal, rust, gray, line = "#102644", "#00776c", "#bd4928", "#465e78", "#d6dfe6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":navy,
                     "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":navy})
fig = plt.figure(figsize=(13.4, 6.55), facecolor="white")
fig.text(.05,.924,"KNOWABILITY ENGINE    /    E6     /     REAL HEAT TRACES",fontsize=11,
         fontweight="bold",color=teal)
fig.text(.05,.815,"The phase gets the scale right, even for the wrong wave",
         fontsize=22,fontweight="bold")
fig.text(.05,.75,"200 pairings across 10 panels. Each trace contains 193 samples at the same fixed scales.",
         fontsize=12,color=gray)
fig.text(.05,.635,"1   Where the phase points",fontsize=14,fontweight="bold")
fig.text(.482,.635,"2   Which wave relationships survive?",fontsize=14,fontweight="bold")
ax = fig.add_axes([.044,.254,.380,.327])
ax.set_aspect("equal")
angles = np.linspace(0,-np.pi,301)
ax.plot(np.cos(angles), np.sin(angles), color=line, lw=3)
ax.plot([-1,1],[0,0],color=line,lw=1.1)
for f in sorted(set(a[1] for a,_ in x)):
    z = np.exp(-1j*np.pi*np.log(f)/np.log(35))
    ax.plot([0,z.real],[0,z.imag],color=line,lw=1,ls="--")
    ax.text(z.real*1.218,z.imag*1.208,str(f),fontsize=12,ha="center",va="center",weight="bold")
for good in [False,True]:
    p = np.array([r["full"]["phase"] for (_,r), b in zip(x,ok,strict=True) if b==good])
    ax.scatter(p[:,0], p[:,1],s=47 if good else 161,facecolors=teal if good else "white",
               edgecolors="white" if good else rust, lw=1.6, zorder=4)
ax.text(.02,.26,"Order conductor",ha="center",va="bottom",fontsize=11,color=gray)
ax.set(xlim=(-1.27,1.27),ylim=(-1.32,.43))
ax.axis("off")
fig.text(.05,.19,"Every orange ring surrounds a green dot.",fontsize=11,fontweight="bold")
fig.text(.05,.135,"The two groups agree on all five scales.",color=gray)
bx = fig.add_axes([.62,.242,.325,.336])
bx.set_xscale("log")
bx.set_xlim(6e-9,3)
bx.set_ylim(-.65,3.76)
bx.set_xticks([1e-8,1e-6,1e-4,1e-2,1.])
bx.set_yticks([3,2,1,0],["64-bit    Valid", "Other", "32-bit    Valid", "Other"])
bx.minorticks_off()
bx.tick_params(axis="both",length=0,pad=8)
for spine in bx.spines.values():
    spine.set_visible(False)
bx.axvspan(6e-9,1e-7,color="#e6f5f1")
bx.axvline(1e-7, color=navy, lw=1.25, ls="--")
bx.axhline(1.5,color=line,lw=.9)
bx.grid(axis="x",color=line,lw=.6)
bx.text(1.5e-7,3.33,"Cutoff",fontsize=10,fontweight="bold")
for name,base in [("full", 2),("rounded",0)]:
    for good in (True,False):
        err = sorted(max(v[name]["op"]["fit"],v[name]["op"]["test"])
                     for (_,v),o in zip(x,ok,strict=True) if o == good)
        jit = .048*((np.arange(len(err))*7)%9-4)
        bx.scatter(err,base+int(good)+jit,s=21 if good else 13,alpha=.81,lw=.2,
                   edgecolors="white",color=teal if good else rust,zorder=4)
        count = sum(v <= 1e-7 for v in err)
        bx.text(.00014,base+int(good),f"{count}/{len(err)} pass",va="center",ha="center",
                fontsize=10.3,bbox=dict(fc="white",ec="none",pad=1.5))
fig.text(.482,.135,"Larger relative error means a worse fit. The same cutoff applies to both.",color=gray,fontsize=10.4)
fig.text(.05,.046,"Green marks 33 valid dilation relationships. Orange marks 167 alternatives. The phase is doubled to remove sign.",
         fontsize=10.7,color=gray)
fig.savefig(HERE/"comparison.png",dpi=130)
