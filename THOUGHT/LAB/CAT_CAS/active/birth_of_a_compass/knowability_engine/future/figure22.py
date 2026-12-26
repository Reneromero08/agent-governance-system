"""Exact dimensions and a prime witness from the graded packets.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from io import BytesIO
import sys
from ledger22 import HERE,read,need
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ink="#132d44"
slate="#486078"
teal="#007766"
violet="#5f44bb"
red="#bf4726"
pale="#eff5f8"
fig=plt.figure(figsize=(14,8.7),facecolor="white")


def text(x,y,s,size=11,color=ink,b=False,align="left"):
    fig.text(x,y,s,va="center",ha=align,fontsize=size,color=color,
             weight="bold" if b else "normal")


def rect(x,y,w,h,color):
    fig.patches.append(Rectangle((x,y),w,h,transform=fig.transFigure,
                                 facecolor=color,edgecolor="none",zorder=-1))


g=read("growth")["rows"]
grades=read("grades")["panels"]
q=read("queries")
plans=read("design")["panels"]
text(.053,.947,"PRIMON     /     KNOWABILITY ENGINE      +      E22",10,teal,True)
text(.053,.887,"How much must survive before we know the question?",23,ink,True)
text(.053,.832,"A single prime adds at most one independent sign measurement to the field totals. Together, the primes recover every mode weight.",11.5,slate)
text(.053,.75,"Independent coordinates required for exact answers",14,ink,True)
text(.053,.708,"Start with six field masses. Add the weights on negative, zero and positive modes at each prime.",9.4,slate)
ax=fig.add_axes((.087,.338,.49,.319))
ax.spines[:].set_visible(False)
ax.set_xlim(0,256)
ax.set_ylim(0,160)
ax.set_xticks([0,32,64,96,128,160,192,224,256])
ax.set_yticks([5,40,80,104,146])
ax.tick_params(length=0,pad=9,colors=slate,labelsize=10)
ax.grid(axis="y",color="#dde6ec",lw=1)
ax.set_xlabel("Prime questions added, in increasing order from 4,099",color=slate,labelpad=10,fontsize=10)
for idx,color in [(1,violet),(0,teal)]:
    r=g[idx]["rank"]
    m=r.index(r[-1])
    ax.step(range(len(r)),r,where="post",lw=2.6,color=color,alpha=.90)
    ax.plot([m,m],[0,r[-1]],ls=(0,(3,3)),lw=1,color=color,alpha=.6)
    ax.scatter([m],[r[-1]],s=65,color=color,edgecolors="white",zorder=5)
    ax.text(m-4,r[-1]+6,f"{r[-1]} after {m}",ha="right",fontsize=10.4,color=color,weight="bold")
for i,(color,tag) in enumerate([(teal,"A    105 modes"),(violet,"B    147 modes")]):
    rect(.10+.182*i,.225,.020,.006,color)
    text(.128+.182*i,.228,tag,10,color,True)
rect(.616,.217,.332,.56,pale)
v,i,j,p,a,b=grades[1]["pairs"]["largest"]
field=q["panels"][1]["field"][i]
text(.64,.739,f"One lost distinction at prime {p:,}",13,ink,True)
text(.64,.685,f"Same field    |    D = \u2212{field:,}    |    Panel B",10,slate)
text(.64,.632,"E21 stores identical field totals for both modes.",10.2,ink)
text(.64,.58,"E22 preserves their opposite responses.",10.2,ink,True)
text(.64,.515,"Normalized prime coefficient   a\u209a / 2",10,slate)
rect(.786,.315,.001,.148,"#95a6b6")
for i0,(m,u) in enumerate([(i,a),(j,b)]):
    z=u/q["scale"]
    y=.433-.089*i0
    x=.786
    c=violet if z>0 else red
    rect(min(x,x+.134*z),y-.018,.134*abs(z),.036,c)
    text(x+(.007 if z>0 else -.007),y,f"{z:+.5f}",10,"white",True,"left" if z>0 else "right")
    text(.648 if z>0 else .919,y,f"Mode {m}",10,ink,True,"left" if z>0 else "right")
text(.64,.259,"A prime separates each of 2,870 lost pairs.",10,ink)
rect(.052,.039,.896,.135,ink)
count=sum(z["stats"]["prime"]["packed"] for z in grades)
for x,top,bot in [(.073,f"{count:,} / {count:,}","prime estimates within tolerance"),
                  (.406,"1,396  /  1,966 bits","A / B payload per recording"),
                  (.688,"1,253  /  1,757 bits","A / B lower bound for all contrasts")]:
    text(x,.121,top,14,"white",True)
    text(x,.078,bot,10,"#c8deea")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=116)
path=HERE/"future.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and path.read_bytes()==buf.getvalue(),"chart drift")
