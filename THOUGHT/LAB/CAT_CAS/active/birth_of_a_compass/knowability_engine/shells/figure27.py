"""Opposing prime answers with a common arithmetic prefix.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from io import BytesIO
from math import log2
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

here=Path(__file__).resolve().parent
def data(name):
    return json.loads((here/(name+".json")).read_bytes())["panels"]

g=data("geometry")
s=data("scores")
ink="#132d43"
slate="#405971"
teal="#007369"
red="#b64019"
tint="#edf4f7"
fig=plt.figure(figsize=(15,9),facecolor="white")
def txt(x,y,text,size=12,c=ink,bold=False,align="left"):
    fig.text(x,y,text,ha=align,va="center",fontsize=size,weight="bold" if bold else "normal",color=c)
def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,fc=c,ec="none",transform=fig.transFigure,zorder=-1))

txt(.048,.949,"PRIMON    /    E27       +       TWO PROJECTIONS OF THE SAME MIXTURES",11,teal,True)
txt(.048,.892,"Hundreds of coefficients agree. The waves still give the pair away.",24,ink,True)
txt(.048,.834,"Two rival mixtures in each field exchange the answers at two distant primes. Their first unequal coefficient is predictable from the field.",13,slate)
txt(.048,.746,"01    Which prefix fixes each answer?",16,ink,True)
txt(.048,.704,"Field D = \u22128,423    /    41 modes    /    40-dimensional simplex",11,slate)
xs=(.057,.266,.346,.431)
for i,k in enumerate(("Question","Norm N","Moment k","Sites")):
    txt(xs[i],.65,k,11,slate,True,"center" if i else "left")
labels=[("two",None),("three",None),("four",None),("sum","A + B"),("eight",None),("left","A"),("right","B"),("difference","A \u2212 B")]
for i,(tag,label) in enumerate(labels):
    y=.602-i*.047
    if i>=5 or i%2==0:
        box(.048,y-.021,.413,.043,"#fff2eb" if i>=5 else tint)
    t=g[0]["tasks"][tag]
    prime=g[0]["targets"].get(tag,{}).get("ticket")
    q=((label+"   " if label else "")+f"{prime[0]:,}") if prime else label
    dep=t["shell"]["depth"]
    sites=data("design")[0]["specs"][tag]
    values=(q,dep+1 if dep is not None else ">8",t["moment"]["depth"],
            sites["first"]["112"]["J"]+1 if sites else "held")
    for j,v in enumerate(values):
        txt(xs[j],y,str(v),12,red if i>=5 and j in (1,3) else ink,i==1 or i==3,"center" if j else "left")
txt(.048,.211,"N and k are exact depths in different summaries.",11,slate)
txt(.048,.178,"Sites count complex readings for the shell filter at 112 bits.",11,slate)
txt(.515,.746,"02    When can the raw waves separate?",16,ink,True)
txt(.515,.704,"Largest real or imaginary gap, in powers of two",11,slate)
a=fig.add_axes([.56,.265,.392,.377])
a.set_xlim(0,50)
a.set_ylim(-92,3)
a.set_yticks([-90,-75,-60,-45,-30,-15,0])
a.set_axisbelow(True)
a.grid(color="#dfe8ec",lw=.8)
a.spines[:].set_visible(False)
a.tick_params(colors=slate,length=0,pad=6,labelsize=10)
a.set_xlabel(r"Critical-line height $t$    ($s=1/2+it$)",color=slate,labelpad=7,fontsize=11)
a.axhspan(-92,-23,color="#f0f5f8")
a.axhline(-23,color=ink,lw=1.2,ls=(0,(4,3)))
a.text(1,-19,"24-bit separation threshold",size=10.5,color=ink)
for i,(p,col) in enumerate(zip(s,(teal,red))):
    r=p["pair"]
    j=r["first24"]
    y=[log2(q)-112 for q in r["gaps"][:101]]
    a.plot([k/2 for k in range(len(y))],y,color=col,lw=2.6)
    a.scatter([j/2],[y[j]],s=86,c=col,edgecolor="white",zorder=5)
    a.vlines(j/2,-92,y[j],color=col,alpha=.6,lw=1.1)
    a.text(j/2,-84,f"{j/2:.1f}",ha="center",color=col,weight="bold",size=12,
           bbox=dict(facecolor="#f0f5f8",edgecolor="none",pad=1))
    txt(.518+i*.221,.178,f"D = \u2212{p['d']:,}    /    {r['split']-1} agree",11,col,True)
box(.048,.044,.905,.093,ink)
vals=s[0]["pair"]["answers"]
fmt=lambda k,j:f"{vals[k][j][0]/2**160:+.6f}".replace("-","\u2212")
txt(.065,.104,f"First field     A moves from {fmt('left',0)} to {fmt('left',1)}.    B makes the reverse move.    Their sum stays at {fmt('sum',0)}.",13,"white",True)
txt(.065,.071,r"At answer radius $2^{-16}$, one interval covers the exact sum. At least 4,096 intervals are needed for A on that same shared prefix.",12,"#d2eaf3")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=145)
dest=here/"shells.png"
if sys.argv[1:]==["--record"]:
    with dest.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:]!=["--check"] or dest.read_bytes()!=buf.getvalue():
    raise ValueError("figure drift")
