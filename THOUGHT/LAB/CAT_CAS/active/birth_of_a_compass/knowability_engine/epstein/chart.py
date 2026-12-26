"""Recreate the explanatory figure from verified tabular results.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B chart.py
"""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parent
rows = json.loads((ROOT/"panel.json").read_text())["rows"]
intervals = json.loads((ROOT/"precision.json").read_text())
navy,teal,red,slate,line = "#122B45","#006F69","#BE4A2A","#415970","#D6E0E6"
mpl.rcParams.update({"font.family":"DejaVu Sans","text.color":navy,"axes.labelcolor":slate,
                     "xtick.color":slate,"ytick.color":slate,"font.size":11})
fig = plt.figure(figsize=(14.4,7.5),dpi=145,facecolor="#FBFCFD")
def label(x,y,txt,size=12,color=navy,weight="normal"):
    fig.text(x,y,txt,fontsize=size,color=color,weight=weight,va="top")
label(.047,.955,"KNOWABILITY ENGINE     /     E1                                      EPSTEIN SPECTRA",10,teal,"bold")
label(.046,.896,"The odd readings can agree forever",27,navy,"bold")
label(.047,.823,"Every pair below shares its entire normalized odd spectrum. A single well-chosen even shell separates it.",13,slate)
label(.047,.727,"01    The first shell that separates each pair",15,navy,"bold")
label(.047,.677,"The six choices were sealed before the reveal.",11,slate)
ax = fig.add_axes([.158,.223,.294,.35],facecolor="none")
ax.set_xlim(0,9.45)
ax.set_ylim(-.5,5.5)
ax.set_yticks(range(6),[r"$D_1$  vs  $D_4$",r"$Q_1$  vs  $D_3$",r"$Q_2$  vs  $D_7$",r"$Q_4$  vs  $D_{15}$",r"$Q_6$  vs  $D_{23}$",r"$Q_8$  vs  $D_{31}$"][::-1])
ax.set_xticks(range(1,9))
ax.tick_params(length=0,pad=6)
ax.spines[:].set_visible(False)
for i,row in enumerate(rows):
    y=5-i
    ax.hlines(y,.9,8.08,color=line,lw=1)
    ax.scatter([1,3,5,7],[y]*4,s=38,color="#90A5B8",zorder=3)
    ax.scatter([row["choice"]],[y],s=105,color=teal,zorder=4)
    ax.text(9.35,y," / ".join(map(str,row["replies"])),ha="center",va="center",fontsize=11.5,color=teal,weight="bold")
ax.text(9.35,5.78,"Replies",ha="center",fontsize=10,color=slate)
ax.set_xlabel("Shell index",labelpad=8)
label(.536,.727,"02    The signal in the whole gas",15,navy,"bold")
label(.536,.677,"Largest separation available anywhere in Re(s) \u2265 2.",11,slate)
ax = fig.add_axes([.599,.223,.342,.364],facecolor="none")
cs=np.array([p["c"] for p in intervals])
lo,hi=(np.array([p[k] for p in intervals])*1e-14 for k in ("lower_units","upper_units"))
ax.set_yscale("log")
ax.set_xscale("log",base=2)
ax.plot(cs,np.full_like(cs,2),lw=2.1,c=teal)
ax.fill_between(cs,lo,hi,color=red,alpha=.2)
ax.vlines(cs,lo,hi,color=red,lw=1.6)
ax.plot(cs,(lo+hi)/2,color=red,lw=1.9,marker="o",ms=4)
ax.set_xticks([2,8,32,128,512,2048,8192],["2","8","32","128","512","2048","8192"])
ax.set_ylim(1e-6,6)
ax.set_xlim(1.65,10000)
ax.set_yticks([1,1e-2,1e-4,1e-6],["1","10\u207b\xb2","10\u207b\u2074","10\u207b\u2076"])
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.grid(axis="y",color=line)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6)
ax.text(4,2.8,"Targeted coefficient gap = 2",color=teal,fontsize=10.5,va="bottom",weight="bold")
ax.annotate("Gas gap at 4096\n\u2248 0.00000630",xy=(4096,6.303e-6),xytext=(14,1.4e-5),fontsize=11,weight="bold",color=red,
            arrowprops=dict(arrowstyle="->",linewidth=1.3,color=red,connectionstyle="arc3,rad=.10"))
ax.set_xlabel(r"Even parameter $c$ in $Q_c$ versus $D_{4c-1}$",labelpad=8)
label(.047,.098,r"$D_k=x^2+ky^2$     $Q_c=x^2+xy+cy^2$     $\bullet$     Gray dots mark odd shells. Green dots mark selected questions.",11,navy)
label(.047,.050,"Gas values show midpoints of analytic bounds, with vertical intervals. The two instruments have different access costs. Absolute gaps only.",10,slate)
fig.savefig(ROOT/"boundary.png")
