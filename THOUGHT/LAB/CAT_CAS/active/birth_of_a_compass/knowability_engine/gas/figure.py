"""Compare permitted-response overlap and share certificates.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py --check
"""
import json
from io import BytesIO
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

root=Path(__file__).parent
short=json.loads((root/"short.json").read_text())
rows=json.loads((root/"design.json").read_text())["certificate"]
navy,muted,teal,brick,light="#142941","#465f74","#00756b","#af4522","#e0e9ec"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False})
fig=plt.figure(figsize=(13,7.4),facecolor="white")


def label(x,y,txt,size=11,col=navy,bold=False,ha="left"):
    fig.text(x,y,txt,size=size,color=col,weight="bold" if bold else "regular",ha=ha,va="center")


label(.055,.944,"KNOWABILITY ENGINE    /    E15     +     GAS MEASUREMENTS",10,teal,True)
label(.055,.88,"Which fields are in the wave?",24,navy,True)
label(.055,.821,"At real part 5/4, a single reading can settle a known pair. Allow mixtures and an entire interval can fail.",12,muted)
label(.055,.728,"01   How far apart are the replies?",13,navy,True)
label(.545,.728,"02   How small a share can we detect?",13,navy,True)
label(.055,.673,"Gap relative to the combined noise radii",10.5,muted)
label(.545,.673,"Error limit per field, in parts per million of total weight",10.5,muted)
ax=fig.add_axes([.062,.328,.392,.288])
bx=fig.add_axes([.547,.328,.392,.288])
for a in (ax,bx):
    a.set_xscale("log")
    a.set_ylim(-.5,1.8)
    a.set_yticks([])
    a.tick_params(axis="x",colors=muted,length=0,pad=7)
    a.minorticks_off()
    a.grid(axis="x",color=light,lw=.8)
ax.set_xlim(.012,92000)
ax.set_xticks([.1,1,10,100,1000,10000],["0.1","1","10","100","1,000","10,000"])
ax.axvspan(.012,1,color="#fbede6")
ax.axvline(1,color=muted,lw=1.2,ls="--")
pair=short["spots"][0]
ratio=(pair["gap_e15"]-1)/pair["noise_pair_e15"]
limit=short["divided"]["uniform_e15"]*2**31*1e-15
for v,y,col in [(ratio,1,teal),(limit,0,brick)]:
    ax.plot([1,v],[y,y],color=col,lw=3)
    ax.scatter([v],[y],c=col,s=92,zorder=4)
ax.text(.017,1.34,"Known pair at height 0",color=navy,weight="bold")
ax.text(ratio,1.29,f">{int(ratio):,}x",color=teal,ha="center",weight="bold")
ax.text(.017,.33,"Two mixtures",color=navy,weight="bold")
ax.text(1.5,0,"<0.063x at every height from -10 to 10",color=brick,va="center",size=9.5)
bx.set_xlim(.45,4700)
bx.set_xticks([1,10,100,1000],["1","10","100","1,000"])
bx.axvspan(.45,1e6/8192,color="#e1f3ef")
bx.axvline(1e6/8192,color=teal,lw=1.2,ls="--")
bx.axvline(1,color=muted,lw=1.2,ls="--")
for key,y,tag,col in [("separate_e12",1,"Separate error allowances",brick),
                      ("joint_e12",0,"Shared energy bound",teal)]:
    x=[r[key]*1e-6 for r in rows]
    dx=[((i*37)%79/79-.5)*.28+y for i in range(len(x))]
    bx.scatter(x,dx,s=11,color=col,alpha=.61,zorder=3,edgecolors="none")
    bx.text(.59,y+.34,tag,color=navy,weight="bold")
    labelval=f"{max(x):,.0f} ppm" if y else f"{max(x):.2f} ppm"
    bx.text(3800,y+.34,labelval,color=col,ha="right",weight="bold")
label(.062,.235,"Below 1, the allowed replies can overlap.",10,muted)
label(.547,.235,"Shaded region clears the 122.07 ppm test. Each dot is one field.",9.5,muted)
fig.add_artist(Rectangle((.05,.049),.899,.12,color="#f1f5f7",zorder=-2,transform=fig.transFigure))
label(.068,.131,"64,885,921 heights per packet",12,navy,True)
label(.068,.087,"Full design cost. The replay certifies rounded channels analytically. All 78 fields clear the detection test. None clears 1 ppm.",10,muted)
out=BytesIO()
fig.savefig(out,format="png",dpi=118)
path=root/"gas.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as f:
        f.write(out.getvalue())
elif sys.argv[1:]!=["--check"] or path.read_bytes()!=out.getvalue():
    raise ValueError("chart drift")
