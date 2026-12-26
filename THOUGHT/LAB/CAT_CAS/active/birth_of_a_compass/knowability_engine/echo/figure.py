"""Display the moment plane and readout counts from the recorded packets.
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
data = json.loads((root/"results.json").read_text())["panels"]
forecast = json.loads((root/"forecast.json").read_text())
d = next(p for p in data if p["d"] == 251)
f = next(p for p in forecast if p["d"] == 251)
p, q = f["p"], f["q"]
A, B = 1+p**-3, 1+q**-3
navy, gray, grid, teal, red = "#112945", "#455d73", "#dae4eb", "#00776b", "#b44422"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10.5, "text.color":navy,
                     "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray})
fig = plt.figure(figsize=(13.5, 6.9), facecolor="white")
label = fig.text
label(.05,.926,"KNOWABILITY ENGINE     /     E7     /     GAS AT s = 2",color=teal,weight="bold",size=11)
label(.05,.84,"Three readings reveal the spread of hidden branches",size=23,weight="bold")
label(.05,.775,"Two distinct primes with the same class action turn a question about waves into a variance test.",
      size=12.5,color=gray)
label(.05,.68,"1    A single branch lies on the curve",weight="bold",size=14)
label(.05,.632,"Discriminant -251    /    primes 3 and 23    /    30 fractional bits",size=10.5,color=gray)
label(.54,.68,"2    When does the observer commit?",weight="bold",size=14)
label(.54,.632,"181 cases across six fields    /    no incorrect decisions",size=10.5,color=gray)
ax = fig.add_axes([.084, .232, .379, .35])
xs = np.linspace(-2.05,2.05,300)
ax.plot(xs,xs**2, color=teal, lw=2, zorder=2)
ax.fill_between(xs,xs**2,4.3,color="#eff6f7")
for c in d["cases"]:
    x,u,z = c["words"][-1][:3]
    v = B*x - (p/q)**2*(A*x-u)
    mu = p**2*(A-u/x)
    moment = (p*q)**2*(z-B*u-A*v+A*B*x)/x
    single = c["truth"] == "one"
    color = teal if single else red
    ax.scatter([mu],[moment],color=color,marker="o" if single else "D",
               s=74,edgecolors="white",lw=1.1,zorder=4)
    if c["name"] == "trace":
        ax.plot([mu,mu],[mu**2,moment],ls="--",color=red,lw=1.8,zorder=3)
        ax.text(mu-.07,.66,"variance\n%.3f" % (moment-mu**2),ha="right",color=red,
                weight="bold",size=10)
ax.set(xlim=(-2.11,2.15),ylim=(-.12,4.31),xticks=[-2,-1,0,1,2],yticks=range(5),
       xlabel="Mean prime response",ylabel="Mean squared response")
ax.grid(axis="y",color=grid,zorder=0)
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6)
ax = fig.add_axes([.64,.232,.298,.35])
for i, stage in enumerate(["2","8","16","24","Bound"]):
    total = 0
    for key,color in [("multiple",red),("one",teal),("open",grid)]:
        n = sum(panel["counts"][str(panel["stages"][i])]["3"].get(key,0) for panel in data)
        ax.barh(4-i,n,left=total,color=color,height=.64)
        if n:
            ax.text(total+n/2,4-i,str(n),ha="center",va="center",color=navy if key=="open"
                    else "white",size=10.5,weight="bold")
        total += n
    assert total == 181
ax.set(yticks=range(5),yticklabels=["30-43 bits","24 bits","16 bits","8 bits","2 bits"],
       xlim=(0,181),xticks=[],ylim=(-.5,4.5))
ax.tick_params(length=0,pad=10)
ax.spines[:].set_visible(False)
for x, color, name in [(.642,red,"Mixture"),(.749,teal,"Single"),(.837,grid,"Unresolved")]:
    label(x,.166,"\u25a0",color=color,size=13)
    label(x+.018,.166,name,color=gray,size=10.5)
label(.05,.064,"The last row uses a sufficient precision set before measuring each field. All occupied weights are at least 1/h.",
      size=11,color=gray)
buf = BytesIO()
fig.savefig(buf,dpi=146,format="png")
path = root/"moments.png"
if sys.argv[1:] == ["--record"]:
    with path.open("xb") as fh:
        fh.write(buf.getvalue())
elif path.read_bytes() != buf.getvalue():
    raise ValueError("figure drift")
