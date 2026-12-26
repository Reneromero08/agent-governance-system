"""Compare the same discriminator on the two independent panels.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
gas = json.loads((here.parent/"trace"/"results.json").read_text())["rows"]
circle = json.loads((here/"results.json").read_text())["rows"]
navy, grey, blue, red = "#102746", "#516582", "#007970", "#b64623"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "text.color": navy, "axes.labelcolor": grey,
                     "xtick.color": grey, "ytick.color": grey})
fig = plt.figure(figsize=(12, 6.25), facecolor="white")
fig.text(.067,.94,"KNOWABILITY ENGINE      /      PRIMON  TO  ROTATIONAL DIFFUSION",weight="bold",
         fontsize=10,color=blue)
fig.text(.067,.858,"The same curve separates two different questions",weight="bold",fontsize=22)
fig.text(.067,.79,"Read the sign of  $Y-X^2$.   Green falls below the curve.   Orange sits above it.",fontsize=13,color=grey)
for i, box in enumerate(([.085,.21,.39,.468], [.57,.21,.39,.468])):
    ax = fig.add_axes(box)
    x = np.linspace(0 if i else -2,1 if i else 2,501)
    ax.plot(x,x**2,color=navy,ls=(0,(4,3)),lw=1.8)
    for label, color in zip((["diffusion","jump"] if i else ["F","G"]), (blue,red)):
        data = ([(r["X"],r["Y"]) for r in circle if r["process"] == label] if i else
                [(r["gas"]["x"],r["gas"]["y"]) for r in gas if r["label"] == label])
        ax.scatter(*zip(*data), s=14 if i else 24, color=color, edgecolor="white", lw=.38, zorder=3)
    ax.set_xlim((-.02,1.01) if i else (-2.1,2.1))
    ax.set_ylim((-.045,1.04) if i else (-2.65,4.25))
    ax.set_xlabel("First cosine moment, X" if i else "Prime 2 estimate, X",labelpad=9)
    ax.set_ylabel("Second cosine moment, Y" if i else "Power 4 estimate, Y",labelpad=7)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#dae1ec",lw=.75)
    ax.tick_params(length=0,pad=6)
    ax.set_title("Movement on a circle" if i else "Change at a split prime",loc="left",
                 fontsize=14,color=navy,weight="bold",pad=14)
    if i:
        ax.text(.255,.52,"Sudden turns",color=red,weight="bold")
        ax.text(.63,.074,"Diffusion",color=blue,weight="bold")
    else:
        ax.text(-.49,2.6,"Restricted",color=red,weight="bold")
        ax.text(-.385,-1.47,"Original",color=blue,weight="bold")
        ax.text(1.065,2.58,"$Y=X^2$",color=navy)
fig.text(.067,.068,"204 arithmetic readings",color=navy,weight="bold")
fig.text(.57,.068,"182 rotor readings",color=navy,weight="bold")
fig.text(.067,.026,"Dots are estimates without added noise. Axes and units differ. The rule was frozen on arithmetic before testing motion.",fontsize=10,color=grey)
fig.savefig(here/"transfer.png",dpi=135)
