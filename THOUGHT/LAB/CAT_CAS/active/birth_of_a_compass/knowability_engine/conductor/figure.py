"""Plot a real anonymous incidence fork and its two discriminating readings.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from bank import forms, total

here = Path(__file__).resolve().parent
targets = json.loads((here/"results.json").read_text())["targets"]
a, b = targets[1:3]
if a["shape"] != b["shape"] or [a["archive"], b["archive"]] != [[-47, 5], [-47, 7]]:
    raise ValueError("not the recorded collision")
navy, grey, red, teal = "#132843", "#475e76", "#b54627", "#00776b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": navy, "axes.labelcolor": grey})
fig = plt.figure(figsize=(12, 5.5), facecolor="white")
fig.text(.05, .93, "KNOWABILITY ENGINE     /     E5     /     DISCRIMINANT  -47",
         color=teal, weight="bold", fontsize=10)
fig.text(.05, .835, "The same prime evidence, two different conductors", weight="bold", fontsize=22)
fig.text(.05, .77, "Both archives give the arrangement at left. Two square readings distinguish 5, 7 and no change.",
         color=grey, fontsize=12)
ax = fig.add_axes([.04,.19,.452,.49])
ax.set_xlim(-.7, 10.3)
ax.set_ylim(-.65, 4.7)
ax.axis("off")
ax.text(-.48,4.21,"3 parent classes",weight="bold",fontsize=13)
ax.text(-.48,-.31,"16 child classes",weight="bold",fontsize=13)
for cx, group in zip([1.0,4.9,8.4],sorted(a["shape"],key=lambda g:-len(g)), strict=True):
    for j, (parent,child) in enumerate(group):
        x = cx + (j-(len(group)-1)/2)*.57
        ax.plot([cx,x],[3.25,.75],lw=1.45,color="#9eb3c4",zorder=0)
        for px, py, val in [(x,.75,2//child),(cx,3.25,2//parent)]:
            ax.add_patch(Circle((px,py),.232,color=navy if val==2 else teal))
            ax.text(px,py,str(val),ha="center",va="center",color="white",fontsize=10,weight="bold")
fig.text(.05,.112, "Each link is one anonymous prime column.", fontsize=11,color=grey)
fig.text(.05,.065, "Digits show representation counts up to sign.", fontsize=11,color=grey)
ax = fig.add_axes([.54,.19,.43,.49])
ax.set_xlim(-.1,3.45)
ax.set_ylim(-.22,3.9)
ax.axis("off")
for j, (x, name) in enumerate([(0,"Target"),(1.67,"25"),(2.72,"49")]):
    ax.text(x,3.55,name,ha="center" if j else "left",weight="bold",fontsize=13)
for i, (f,label) in enumerate([(1,"Unchanged"), (5,"Conductor 5"), (7,"Conductor 7")]):
    y = 2.73-i*1.09
    ax.text(0,y,label,va="center",weight="bold",fontsize=12)
    for j,n in enumerate([25,49]):
        value = total(47*f*f,n)
        odd = value%2
        ax.text(1.67+j*1.05,y,f"{value}   {'odd' if odd else 'even'}",ha="center",va="center",
                bbox=dict(boxstyle="round,pad=.50",ec="none",fc="#e5f5f0" if odd else "#ffebe1"),
                color=teal if odd else red,weight="bold")
    ax.plot([0,3.2],[y-.53]*2,lw=.8,color="#d5e2e9")
fig.text(.54,.112, "Only odd or even reaches the decision rule.",fontsize=11,color=grey)
fig.text(.54,.065, "Full counts shown for explanation. Some paths stop at 25.",fontsize=10.4,color=grey)
fig.savefig(here/"fork.png", dpi=130)
