"""Draw the first-reply plane, a matched pair and the measured switch.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py --check
"""
import sys
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from core import F,ROOT,load,channels,dot

ink,muted,grid = "#132d44","#456077","#d9e2e9"
blue,rust = "#056d70","#bb4422"
data,rule,score = map(load,("dictionary","policy","grade"))
A = channels(data["gas"])
gas = rule["gas"]
fig = plt.figure(figsize=(13.4,8.45),facecolor="white")


def label(x,y,s,size=11,color=ink,bold=False):
    fig.text(x,y,s,size=size,va="center",color=color,weight="bold" if bold else "normal")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelcolor=muted,labelsize=9,pad=5)
    ax.set_axisbelow(True)
    ax.grid(color=grid,lw=.7)


label(.046,.944,"KNOWABILITY ENGINE    /    E17      +      COMPLEX GAS MEASUREMENTS",10,blue,True)
label(.046,.882,"One reading tells the Compass where to look next",23,ink,True)
label(.046,.826,"At most three of seven waves contribute. Every fixed pair can fail. The first reply locates the risk before the second site is chosen.",11.4,muted)
label(.046,.75,"01    Where could a fixed pair fail?",13,ink,True)
label(.534,.75,"02    Two mixtures hidden at heights 20 and 40",13,ink,True)
ax = fig.add_axes([.101,.372,.352,.312])
style(ax)
ax.set_xlabel("Real part at height 20",color=muted)
ax.set_ylabel("Imaginary part at height 20",color=muted,labelpad=8)
for pair,marker,col in (("13","o",blue),("12","X",rust)):
    pts = [[float(F(x)) for x in a["center"]] for a in gas["pairs"][pair]["boxes"]]
    ax.scatter(*zip(*pts),s=104,marker=marker,color=col,edgecolor="white",linewidth=.8,zorder=3)
u,v = map(lambda t:float(F(t)),gas["pairs"]["12"]["boxes"][0]["center"])
ax.annotate("Example at right",xy=(u,v),xytext=(.968,-.82),fontsize=10,color=rust,
            arrowprops=dict(arrowstyle="->",color=rust,shrinkB=7))
ax.set_xlim(.81,1.16)
ax.set_ylim(-1.36,-.692)
label(.046,.270,"X   Ask at 60 instead of 40",10.5,rust,True)
label(.268,.270,"o   Ask at 40 instead of 60",10.5,blue,True)
label(.046,.230,"Markers enlarged. The largest box half-width is below 0.0000001.",9.5,muted)
label(.046,.198,"Opposite boxes stay at least 0.01084 apart in one coordinate.",9.5,muted)
delta = list(map(F,gas["pairs"]["12"]["boxes"][0]["delta"]))
x,y = [[max(F(0),v*t) for v in delta] for t in (1,-1)]
ax = fig.add_axes([.541,.477,.40,.203])
style(ax)
ax.grid(False,axis="x")
for j,(w,col) in enumerate(((x,rust),(y,blue))):
    ax.bar(range(7),list(map(float,w)),color=col,width=.56)
    for i,v in enumerate(w):
        if v:
            ax.text(i,float(v)+.013,f"{float(v):.1%}",ha="center",color=col,fontsize=9,weight="bold")
ax.set_xticks(range(7),["-"+str(d) for d in data["fields"]])
ax.set_yticks([])
ax.set_ylim(0,.54)
label(.544,.408,"FIELD SHARE",9,muted,True)
label(.715,.408,"Mixture A",10,rust,True)
label(.84,.408,"Mixture B",10,blue,True)
for j in range(3):
    y0 = .358-j*.065
    vals = [complex(float(dot(A[2*j],z)),float(dot(A[2*j+1],z))) for z in (x,y)]
    label(.544,y0,"Height "+str(20*(j+1)),10,ink,j==2)
    for a,z in zip((.683,.828),vals):
        label(a,y0,f"{z.real:.4f} {z.imag:+.4f}i",10,ink,j==2)
label(.544,.187,"Both allow the same replies at 20 and 40. Height 60 separates them.",9.4,muted)
fig.add_artist(Rectangle((.043,.037),.913,.105,transform=fig.transFigure,
                         linewidth=0,color="#eef5f6",zorder=-2))
for a,tag,title in ((.057,"gas","Seven class waves"),(.515,"cycle","Cycle of length 17")):
    row = score[tag]
    bound = float(F(rule[tag]["adaptive"]))*1e6
    label(a,.103,title,10,blue,True)
    label(a,.068,f"{row['cases']} checks   /   2 readings   /   worst-case error below {(int(bound*1000)+1)/1000:.3f} ppm",10.4,ink)
buf=BytesIO()
fig.savefig(buf,format="png",dpi=122)
p=ROOT/"switch.png"
if sys.argv[1:]==["--record"]:
    with p.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:]!=["--check"] or p.read_bytes()!=buf.getvalue():
    raise ValueError("chart drift")
