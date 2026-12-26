"""Question-by-question comparisons and two entropy transitions.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from io import BytesIO
from receipts import read,need,HERE
import sys

panels=read("audit")["panels"]
fig=plt.figure(figsize=(13.6,9.4),facecolor="white")
navy="#122940"
slate="#486077"
faint="#dfebef"
teal="#007468"
rust="#b23b21"
sky="#eff6f7"


def text(x,y,s,n=11,c=navy,b=False,align="left"):
    fig.text(x,y,s,ha=align,va="center",fontsize=n,color=c,
             fontweight="bold" if b else "normal")


def box(x,y,w,h,c):
    fig.patches.append(Rectangle((x,y),w,h,facecolor=c,edgecolor="none",
                                 transform=fig.transFigure,zorder=-1))


text(.047,.955,"PRIMON     /     KNOWABILITY ENGINE     +     E20",10,teal,True)
text(.047,.907,"One scalar per site kept the answer on all 20 questions",23,navy,True)
text(.047,.862,"Each question separates two triples of fields. Sites run from height 104 down to 25. Lower counts mean earlier certainty.",11,slate)
for i,p in enumerate(panels):
    x=.048+i*.483
    letter="AB"[i]
    text(x,.805,letter+"     "+str(p["rank"])+" waves   /   "+str(p["rank"]-2)+" dimensions",13,navy,True)
    ax=fig.add_axes([x+.050,.434,.329,.31])
    ax.set_xlim(0,86)
    ax.set_ylim(-.6,9.6)
    ax.set_yticks([])
    ax.set_xticks(range(0,81,20))
    ax.tick_params(axis="x",length=0,pad=5,colors=slate,labelsize=9)
    ax.grid(axis="x",color=faint,linewidth=.9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j,t in enumerate(p["tasks"]):
        y=9-j
        cut="".join(map(str,t["cut"]))
        raw=t["prices"]["raw"]
        basic=min(t["prices"][k] or 81 for k in ("centroid","imag","real"))
        if i==1 and j>=8:
            ax.axhspan(y-.45,y+.45,color=sky,zorder=0)
        ax.text(-3,y,letter+cut,va="center",ha="right",fontsize=9.5,color=navy,
                weight="bold" if i==1 and j>=8 else "normal")
        ax.plot([raw,min(basic,80)],[y,y],color="#a3b9c6",lw=1.6,zorder=2)
        ax.scatter([raw],[y],s=40,color=teal,zorder=4)
        ax.text(raw-1.85,y,str(raw),va="center",ha="right",color=teal,fontsize=9,weight="bold")
        if basic==81:
            ax.text(80,y,">",ha="center",va="center",fontsize=13,color=rust,weight="bold")
        else:
            ax.scatter([basic],[y],s=39,facecolors="white",edgecolors=rust,lw=1.65,zorder=3)
            ax.text(basic+1.8,y,str(basic),va="center",ha="left",color=rust,fontsize=9)
    text(x,.766,"Triple",9,slate)
    text(x+.055,.766,"Number of sites",9,slate)
text(.05,.375,"Filled teal",10,teal,True)
text(.116,.375,"Compass and full complex tie",10,navy)
text(.365,.375,"Open red",10,rust,True)
text(.433,.375,"Best of real, imaginary or centroid",10,navy)
text(.735,.375,">",12,rust,True)
text(.752,.375,"Still ambiguous after 80",10,navy)
box(.048,.345,.903,.002,faint)
text(.05,.31,"Same shape, different cost",15,navy,True)
text(.05,.265,"B035 and B045 swap two 34-mode fields.",11,slate)
text(.05,.229,"Both have 73 versus 74 modes and 5,402 vertices.",11,slate)
text(.05,.177,"At 19 sites both leave 107 signed dimensions.",11,navy,True)
text(.05,.14,"Only B035 has ruled out every positive rival.",11,navy,True)
ax=fig.add_axes([.553,.15,.375,.136])
ax.set_xlim(0,80)
ax.set_ylim(-.20,1.18)
ax.set_xticks([0,19,51,80])
ax.set_yticks([0,1],["0 bits","1 bit"])
ax.tick_params(length=0,labelsize=9,colors=slate,pad=7)
for spine in ax.spines.values():
    spine.set_visible(False)
for j,c in [(9,rust),(8,teal)]:
    k=panels[1]["tasks"][j]["prices"]["raw"]
    ax.plot([0,k,k,80],[1,1,0,0],color=c,lw=2.3,linestyle="--" if j==9 else "-")
    ax.text(k+1.65,.52,"B0"+("45" if j==9 else "35"),ha="left",va="center",
            size=10,weight="bold",color=c)
text(.55,.31,"Worst-case answer entropy by sites acquired",11,navy,True)
box(.048,.038,.903,.056,navy)
text(.063,.066,"A and B use independent arithmetic panels. Each three-digit label names one side of the split. The other three fields form its rival.",10,"white")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=116)
file=HERE/"entropy.png"
if sys.argv[1:]==["--record"]:
    with file.open("xb") as out:
        out.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and file.read_bytes()==buf.getvalue(),"figure drift")
