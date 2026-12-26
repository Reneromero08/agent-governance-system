"""Illustrate a genuine alias and a strict exposure from the sealed spectra.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from io import BytesIO
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
F, G = [json.loads((root/s).read_text()) for s in ["forecast.json", "sealed.json"]]
blue, gray, grid, teal, red = "#102541", "#425c72", "#dae4eb", "#00776b", "#b44422"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":blue,
                     "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray})
fig = plt.figure(figsize=(13.4, 7.0), facecolor="white")
fig.text(.05,.925,"KNOWABILITY ENGINE     /     E8     /     MEASUREMENT GEOMETRY",color=teal,weight="bold",size=11)
fig.text(.05,.844,"When can a mixture pass for one wave?",size=24,weight="bold")
fig.text(.05,.785,"A point inside a triangle can be copied by blending the corners. On a parabola, no blend of the other points can do that.",
         size=12,color=gray)
fig.text(.05,.686,"1    A hidden mixture at discriminant -37363",weight="bold",size=14)
fig.text(.05,.64,"Five modes share the same response at prime 11.",size=11,color=gray)
fig.text(.535,.686,"2    The same test on the tesseract",weight="bold",size=14)
fig.text(.535,.64,"All five spectral layers survive as exposed points.",size=11,color=gray)
ax = fig.add_axes([.106,.226,.335,.356])
bx = fig.add_axes([.581,.226,.346,.356])
for plot in (ax,bx):
    plot.spines[:].set_visible(False)
    plot.tick_params(length=0,pad=6)
    plot.grid(color=grid,zorder=0,lw=.8)
    plot.set_axisbelow(True)
f, g = F[8], G[8]
pts = np.array(f["proposed"])[:,[f["moves"].index(p) for p in [11,13,23]]]*1.e-9
alias = g["alias"]
i = alias["pure"]
corner = pts[alias["support"],1:]
target = pts[i,1:]
assert np.max(abs(np.array(alias["effective"],float) @ corner-target)) < 1.e-7
ax.fill(*corner.T,color="#f9e9df",ec=red,lw=1.3)
for k, ((x,y),w) in enumerate(zip(corner,alias["effective"])):
    ax.scatter(x,y,s=102,color=red,zorder=3,ec="white")
    ax.annotate("%.1f%%" % (100*float(w)),(x,y),xytext=[(-1,12),(12,-10),(13,1)][k],
                textcoords="offset points",weight="bold",ha="right" if k==0 else "left",
                color=red,size=10)
ax.scatter(*target,marker="D",s=95,ec="white",color=blue,zorder=6)
ax.annotate("Exact match",target,xytext=(-.15,1.65),ha="left",weight="bold",size=10.5,
            arrowprops=dict(arrowstyle='->',color=blue,lw=1.3,shrinkB=9))
rest = [j for j,v in enumerate(pts) if v[0] == pts[i,0] and j not in alias["support"]+[i]]
ax.scatter(*pts[rest,1:].T,s=70,fc="white",edgecolors=gray,lw=1.8)
ax.set(xlim=(-2,2.4),ylim=(-2.25,2.5),xticks=[-1.618,0,.618,2],yticks=[-1.618,0,.618,2],
       xlabel="Prime 13 response",ylabel="Prime 23 response")
ax.set_xticklabels(["-1.618","0","0.618","2"])
ax.set_yticklabels(["-1.618","0","0.618","2"])
f, g = F[9], G[9]
x,y = np.array(f["proposed"])[:,[f["moves"].index([0,r]) for r in [3,2]]].T*1.e-9
assert np.max(abs(x*x-4-2*y)) < 1.e-7
ts = np.linspace(-4.15,4.15,300)
bx.plot(ts,(ts*ts-4)/2,color=teal,lw=2)
bx.scatter(x,y,s=104,color=teal,edgecolors="white",zorder=3)
bx.plot([-4,4],[6,6],color=red,ls="--",lw=1.6)
bx.scatter([-2],[6],color=red,marker="D",s=84,zorder=4)
bx.annotate("",(-2,.44),(-2,5.57),arrowprops=dict(arrowstyle="<->",color=red,lw=1.55))
bx.text(-1.84,3,"Gap of 6",color=red,size=11,weight="bold")
bx.text(1.52,2.1,"Pure layers",color=teal,size=10.5,weight="bold",ha="center")
bx.set(xticks=[-4,-2,0,2,4],yticks=[-2,0,2,4,6],xlim=(-4.5,4.5),ylim=(-2.6,6.83),
       xlabel="Distance 3 response",ylabel="Distance 2 response")
fig.text(.05,.077,"Primes 43 and 47 complete the five-prime test.",size=11,weight="bold",color=blue)
fig.text(.535,.077,"The distance 3 tie breaks at distance 2.",size=11,weight="bold",color=blue)
buf = BytesIO()
fig.savefig(buf,dpi=132,format="png")
out = root/"exposed.png"
if sys.argv[1:] == ["--record"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
elif out.read_bytes() != buf.getvalue():
    raise ValueError("figure drift")
