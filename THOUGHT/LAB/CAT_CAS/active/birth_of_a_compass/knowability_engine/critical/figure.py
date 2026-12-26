"""Show the projected arithmetic and the actual certificate costs.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from ledger import HERE,read,need,S
from io import BytesIO
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

r=read("rule")
v=read("verified")
a=read("transfer")
h=read("observed")
ink="#10283e"
muted="#465f75"
teal="#007770"
red="#b63a25"
paper="#eaf2f5"
palette=["#8253aa",teal,"#2663aa",red,"#af6610","#4c7836","#885373"]
fig=plt.figure(figsize=(13,9),facecolor="white")


def tag(x,y,text,size=11,c=ink,strong=False,ha="left"):
    fig.text(x,y,text,va="center",ha=ha,fontsize=size,color=c,
             weight="bold" if strong else "normal")


def box(x,y,w,height,c):
    fig.patches.append(Rectangle((x,y),w,height,transform=fig.transFigure,
                                 facecolor=c,edgecolor="none"))


tag(.05,.955,"PRIMON    /    KNOWABILITY ENGINE     +     E19",10,teal,True)
tag(.05,.899,"Seven lines of phase reveal one hidden coordinate",23,ink,True)
tag(.05,.85,"Anonymous training at 24 heights predicted all 21 pairwise contrasts at the next 16. Two complex readings broke the E18 tie.",11,muted)
tag(.05,.784,"01    The 89 waves at height 40",13,ink,True)
tag(.507,.784,"02    Predictions before the labels were revealed",13,ink,True)
ax=fig.add_axes([.05,.415,.263,.348])
ax.set_aspect("equal")
ax.set_xlim(-1.04,1.04)
ax.set_ylim(-1.04,1.04)
ax.axhline(0,color=paper,zorder=0)
ax.axvline(0,color=paper,zorder=0)
ax.axis("off")
c=np.array(h["critical"][-1],float)[h["key"]]/S
norm=np.linalg.norm(c,axis=-1)
z=c/norm[:,None]*(np.arcsinh(norm*3)/np.arcsinh(max(norm)*3))[:,None]
for i,g in enumerate(r["groups"]):
    line=c[g[0]]/norm[g[0]]
    ax.plot(*np.stack((-line,line)).T,color=palette[i],lw=1,alpha=.56)
    ax.scatter(*z[g].T,s=23,color=palette[i],edgecolors="white",lw=.5,zorder=2)
tag(.325,.725,"Field",9,muted,True)
tag(.443,.725,"Modes",9,muted,True,"right")
for j,i in enumerate(np.argsort(a["fields"])):
    y=.692-.034*j
    box(.324,y-.005,.009,.01,palette[i])
    tag(.34,y,"$-"+str(a["fields"][i])+"$",10,ink)
    tag(.44,y,str(len(r["groups"][i])),10,ink,False,"right")
tag(.05,.403,"Angle preserved. Radius uses asinh to show faint waves.",9,muted)
ax=fig.add_axes([.547,.481,.402,.247])
ax.set_xlim(1,40)
ax.set_ylim(-.035,1.05)
ax.set_yticks([0,.5,1])
ax.set_xticks([1,8,16,24,32,40])
ax.axvspan(24.5,40.5,facecolor=paper,zorder=0)
ax.grid(axis="y",color="#cedae1",alpha=.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(axis="both",labelsize=9,colors=muted,length=0,pad=6)
ax.set_ylabel("Squared contrast",color=muted,fontsize=10)
x=np.array(read("training"))
x=x/np.linalg.norm(x,axis=-1,keepdims=True)
for j,i in enumerate([0,11,15]):
    u,w=r["pairs"][i]
    p,q=r["groups"][u][0],r["groups"][w][0]
    y=(x[:,p,0]*x[:,q,1]-x[:,p,1]*x[:,q,0])**2
    col=[teal,red,ink][j]
    ax.plot(range(1,25),y,color=col,lw=2)
    ax.plot(range(24,41),[y[-1]]+r["forecast"][i]["values"],color=col,lw=1.3)
    ax.scatter(range(25,41),a["actual"][i],s=16,color="white",edgecolors=col,zorder=2)
    tag(.531+j*.145,.431,str(a["fields"][u])+" / "+str(a["fields"][w]),9,col,True)
tag(.55,.747,"Training",9,muted)
tag(.795,.747,"Forecast   +   observed dots",9,teal,True)
tag(.51,.403,"Three of 21 contrasts shown. Horizontal axis gives height t.",9,muted)
box(.05,.367,.90,.002,paper)
tag(.05,.332,"03    What rules out the rivals?",13,ink,True)
tag(.507,.332,"04    Additional readings to separate the supports",13,ink,True)
for x,title in [(.052,"Critical heights"),(.302,"Signed dim."),(.45,"Positive rivals")]:
    tag(x,.286,title,9,muted,True,"left" if x<.1 else "right")
for i,(s,n,t) in enumerate([("None",v["old"]["dimension"],"Yes"),
                           ("40",v["paths"]["complex"][0]["dimension"],"Yes"),
                           ("40 and 39",read("geometry")["affine"]["free"],"None")]):
    y=.245-.05*i
    if i==2:
        box(.05,y-.021,.408,.042,paper)
    tag(.058,y,s,11,ink,i==2)
    tag(.30,y,str(n),11,ink,True,"right")
    tag(.45,y,t,11,red if i!=2 else teal,True,"right")
for i,(k,title) in enumerate([("complex","Ranked, both components"),("relation","Learned scalar only"),
                              ("real","Ranked, real only"),("first","Critical, ascending"),
                              ("gas_ranked","Ordinary gas, ranked"),("gas","Ordinary gas, ascending")]):
    n=len(v["paths"][k])
    y=.284-i*.033
    color=teal if i==0 else muted
    tag(.51,y,title,9.7,color,i==0)
    box(.73,y-.008,.031*n,.016,color)
    tag(.74+.031*n,y,str(n),10,color,True)
box(.05,.027,.90,.064,ink)
tag(.065,.059,"All paths start with 29 complex gas readings. Verdicts apply to the two E18 supports. Reversing the critical grid also starts at 40 and 39.",10,"white")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=122)
f=HERE/"critical.png"
if sys.argv[1:]==["--record"]:
    with f.open("xb") as out:
        out.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and f.read_bytes()==buf.getvalue(),"figure drift")
