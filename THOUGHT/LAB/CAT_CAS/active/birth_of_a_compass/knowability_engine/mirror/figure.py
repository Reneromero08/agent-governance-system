"""Draw the held-out coordinates and compare detection with simple checks.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
from io import BytesIO
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

here = Path(__file__).resolve().parent
cases = json.loads((here/"signals.json").read_text())["cases"]
spins = json.loads((here/"spin.json").read_text())
ink, slate, pale, teal, rust = "#122c49", "#415b70", "#e5edf2", "#00746c", "#b74720"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.labelcolor":slate,
                     "xtick.color":slate,"ytick.color":slate,"font.size":11})
f = plt.figure(figsize=(13.6, 7.25), facecolor="white")
def title(x, y, label, size=11, color=ink, bold=False):
    f.text(x, y, label, size=size, color=color, weight="bold" if bold else "normal")
title(.05,.925,"KNOWABILITY ENGINE     /     E9     /     REFLECTION",11,teal,True)
title(.05,.845,"One reflection can hide a mixture",25,ink,True)
title(.05,.783,"Both rivals match the ordinary readings and both chosen prime responses. Each also matches one reflected value.",12,slate)
title(.05,.694,"1     Two ways to imitate field \u2212227",14,ink,True)
title(.05,.647,"A ratio of 1 means exact agreement at that point.",11,slate)
title(.535,.694,"2     How often did each check expose the rival?",14,ink,True)
title(.535,.647,"Each column uses the same cases for all four checks.",11,slate)
a = f.add_axes([.115,.245,.326,.33])
a.spines[:].set_visible(False)
a.set_xlim(-.065,1.45)
a.set_ylim(-1.7,15.1)
a.xaxis.set_major_locator(FixedLocator([0,.5,1,1.4]))
a.yaxis.set_major_locator(FixedLocator([1,5,9,13]))
a.xaxis.set_major_formatter(FixedFormatter(["0","0.5","1","1.4"]))
a.grid(color=pale, zorder=0)
a.axhline(1, color=teal, lw=1.3, ls="--")
a.axvline(1, color=teal, lw=1.3, ls="--")
a.tick_params(length=0,pad=7)
a.set_xlabel("First reflection   /   expected",labelpad=10)
a.set_ylabel("Second reflection   /   expected",labelpad=8)
for key, label, offset in (("keep_m","Rival A",(-134,-3)),("keep_n","Rival B",(0,16)),("target","Target",(10,12))):
    u,v,w,z = cases[0]["records"][key]["words"]
    x,y = w/u,z/v
    col = teal if key == "target" else rust
    a.scatter(x,y,c=col,s=128,zorder=4,edgecolors="white",linewidth=1.5)
    txt = label+f"\n({x:.3g}, {y:.3g})"
    a.annotate(txt,(x,y),xytext=offset,textcoords="offset points",color=col,weight="bold",fontsize=11)
records = [row["records"][k] for row in cases for k in ("keep_m","keep_n")]
counts = [r[k]["counts"] for r in spins for k in ("keep_2","keep_3")]
na, ns = len(records),sum(d["exact"] for d in counts)
title(.68,.562,"Arithmetic",11,slate,True)
title(.832,.562,"Spin graphs",11,slate,True)
for i,(label,metric,field) in enumerate([("First pair","first","first_rejects"),("Second pair","second","second_rejects"),
                                       ("Both pairs","foreign","verdict"),("One coefficient","coefficient","a2_rejects")]):
    y = .49-i*.078
    col = teal if i >= 2 else rust
    title(.535,y,label,11,ink,i==2)
    va = sum(x[field]=="foreign" if field=="verdict" else x[field] for x in records)
    vs = sum(d[metric] for d in counts)
    for left,k,n in ((.68,va,na),(.832,vs,ns)):
        title(left,y,f"{k:,} / {n:,}",11,col,True)
        f.add_artist(plt.Rectangle((left,y-.017),.104,.006,facecolor=pale,transform=f.transFigure))
        f.add_artist(plt.Rectangle((left,y-.017),.104*k/n,.006,facecolor=col,transform=f.transFigure))
title(.535,.18,"The coefficient check tied on these constructed cases.",10.5,slate)
title(.535,.143,"The two-pair proof also covers unlisted sizes.",10.5,slate)
title(.05,.055,"Fixed positive amplitudes  /  48 fractional bits after correction  /  Counts are constructed examples, not estimated success rates.",10,slate)
buf=BytesIO()
f.savefig(buf,format="png",dpi=155)
path=here/"reflection.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as fp:
        fp.write(buf.getvalue())
elif sys.argv[1:] or path.read_bytes()!=buf.getvalue():
    raise ValueError("figure drift")
