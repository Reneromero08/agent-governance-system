"""Plot sealed pair gaps against the independently acquired measurements.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from io import BytesIO
import sys
from data24 import HERE,S,read,need
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap

ink="#132b43"
slate="#455f76"
green="#00695e"
orange="#be4723"
purple="#6546aa"
light="#eaf1f6"
fig=plt.figure(figsize=(14.4,8.6),facecolor="white")
cases=read("forecasts")["panels"]
verified=read("scores")["panels"]


def txt(x,y,s,size=11,color=ink,b=False,align="left"):
    fig.text(x,y,s,va="center",ha=align,fontsize=size,color=color,
             weight="bold" if b else "normal")


def bar(x,y,w,h,color):
    fig.patches.append(Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,lw=0,zorder=-2))


txt(.049,.946,"PRIMON    /    E24        +        ANONYMOUS CRITICAL-LINE MIXTURES",10,green,True)
txt(.049,.882,"Which product reveals the missing direction?",25,ink,True)
txt(.049,.824,"Each tile is one unmeasured product. The Compass chose the outlined tile before direct evaluation.",13,slate)
bar(.05,.784,.90,.0018,ink)
for j,(f,r) in enumerate(zip(cases,verified,strict=True)):
    x=.05+j*.477
    need(r["strict_best"] and r["separated"]==f["separations"] and not r["unresolved"],"pair check")
    need(all(r["results"][key]["checked"]==576 for key in ["choice","single","next"]),"control")
    txt(x,.734,["Class characters","Quadratic Dirichlet characters"][j],15,ink,True)
    txt(x+.412,.734,f'{r["separated"]} / 96 separate',11,green,True,"right")
    a=fig.add_axes([x+.032,.365,.37,.315])
    colors=[light,"#b9ded5","#62b6aa","#188878","#02584e"]
    def color(g):
        if g<=2**-31:
            return 0
        return 1+sum(g>=v for v in [1e-5,1e-4,1e-3])
    data=[color(t/S) for t in f["gap_floors"]]
    a.imshow([data[12*k:12*k+12] for k in range(8)],cmap=ListedColormap(colors),
             vmin=0,vmax=4,aspect="auto",interpolation="nearest")
    for k in range(96):
        y0,x0=divmod(k,12)
        a.add_patch(Rectangle((x0-.5,y0-.5),1,1,ec="white",lw=1.9,fc="none"))
        if k==f["best"]:
            a.add_patch(Rectangle((x0-.45,y0-.45),.9,.9,ec=orange,lw=3.5,fc="none"))
            a.plot(x0,y0,"o",color="white",ms=5)
    a.set_xticks(range(12),range(1,13))
    a.set_yticks(range(8),range(1,9))
    a.set_ylabel("Multiplier",fontsize=10,color=slate)
    a.tick_params(length=0,colors=slate,labelsize=9,pad=4)
    a.set_xlabel("Partner",fontsize=10,color=slate,labelpad=4)
    for spine in a.spines.values():
        spine.set_visible(False)
    g=r["results"]["choice"]
    txt(x,.225,"Chosen response gap",11,slate)
    txt(x+.164,.225,f'{g["pair_lower"]/S:.6f}',12,orange,True)
    txt(x+.412,.225,f'{g["checked"]} / 576 answers passed',10,green,True,"right")
    txt(x,.179,f'{r["baseline_blocked"]} of 32 future answers provably out of reach on the pair before the extra reading.',9.6,ink)
txt(.05,.278,"Predicted absolute gap",10,ink,True)
for i,t in enumerate(["No split","Below 0.00001","0.00001 to 0.0001","0.0001 to 0.001","At least 0.001"]):
    x=.207+i*.15
    bar(x,.269,.014,.019,colors[i])
    txt(x+.02,.278,t,9.5,slate)
bar(.05,.047,.9,.089,light)
txt(.067,.103,"Simpler controls tied.",11,ink,True)
txt(.238,.103,"One calibrated prime or the next wave height also recovered every target on both panels.",11,ink)
txt(.067,.072,r"Full setup per panel used 34 mixed calibration sources. Answer tolerance $2^{-16}$, reading error $2^{-32}$. Candidate and target products were withheld.",10,slate)
buf=BytesIO()
fig.savefig(buf,dpi=140,format="png",metadata={"Software":"E24"})
path=HERE/"channels.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as out:
        out.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and path.read_bytes()==buf.getvalue(),"image drift")
print("figure verified")
