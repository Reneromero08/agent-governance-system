"""Display exact menu costs and a pair that hides at eleven paid sites.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py --check
"""
import sys
from io import BytesIO
from math import hypot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import read,HERE,H,E,S

ink="#172b42"
gray="#40576e"
line="#dae3ea"
teal="#067762"
warm="#b44825"
fig=plt.figure(figsize=(13.1,8.1),facecolor="white")


def txt(x,y,text,size=10,col=ink,bold=False,ha="left"):
    fig.text(x,y,text,size=size,color=col,weight="bold" if bold else "normal",ha=ha,va="center")


def bar(x,y,w,h,color):
    fig.add_artist(Rectangle((x,y),w,h,color=color,linewidth=0,transform=fig.transFigure,zorder=-2))


audit=read("audit")
rules=read("filters")["panels"]
bank=read("bank16")
txt(.054,.948,"KNOWABILITY ENGINE     /     E16     +     DIRECT COMPLEX MEASUREMENTS",10,teal,True)
txt(.054,.884,"How many readings force an answer?",24,ink,True)
txt(.054,.829,"A fixed schedule reaches the minimum on each menu. Choosing later sites adaptively cannot lower the worst-case cost.",11.6,gray)
bar(.05,.574,.9,.21,"#f1f5f8")
for x,t in zip([.066,.321,.454,.607,.768],["PANEL","DIRECTIONS","READS / SITES","SHORTER SETS","MAX. ERROR BOUND"]):
    txt(x,.752,t,9,gray,True)
for i,(k,tag) in enumerate([("gas256","Gas    263, 271, 311"),("gas512","Gas    599, 607, 631"),("walk","Cycles    11, 13, 17")]):
    row=rules[k]["plan"]
    y=.697-i*.047
    n=audit[k]["lower"]["count"]
    txt(.066,y,tag,11,ink,True)
    txt(.321,y,str(len(bank[k]["columns"])),11)
    txt(.454,y,f'{len(row["sites"])}  /  {len(bank[k]["rows"])}',12,teal,True)
    txt(.607,y,f'{n} of {n} fooled',10)
    txt(.768,y,f'{max(row["limits_e15"])/1e9:.6f} ppm',11,ink,True)
txt(.054,.524,"One pair of mixtures that hides at 11 sites",14,ink,True)
txt(.054,.475,"The dots show the gap between two possible gas readings, relative to the sum of their allowed error radii.",10.5,gray)
tag="gas512"
w=audit[tag]["lower"]
witness=next(q for q in read("rivals")["panels"][tag]["paths"] if q["drop"]==w["smallest"]["dropped"])
ax=fig.add_axes([.102,.171,.512,.26])
ax.set_yscale("log")
ax.set_ylim(1e-10,1e10)
ax.set_xlim(.35,14.65)
ax.axhspan(1e-10,1,color="#e3f3ee")
ax.axhline(1,color=gray,lw=1,ls="--")
for j,row in enumerate(bank[tag]["rows"]):
    means=[]
    for sign in (-1,1):
        num=[sum(a[q]*(H+b*sign) for a,b in zip(row,witness["z"])) for q in (0,1)]
        means.append(complex(*num)/(S*w["denominator"]))
    delta=[2*sum(a[q]*b for a,b in zip(row,witness["z"])) for q in (0,1)]
    ratio=hypot(*delta)*E/(S*w["denominator"]*sum(max(1,abs(v)) for v in means))
    outside=j in witness["drop"]
    color=warm if outside else teal
    ax.vlines(j+1,1,ratio,color=color,lw=1.4)
    ax.scatter([j+1],[ratio],s=56,c=color,zorder=4,linewidths=.75,edgecolors="white")
ax.set_yticks([1e-8,1e-4,1,1e4,1e8])
ax.set_xticks(range(1,15))
ax.minorticks_off()
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=5,colors=gray)
ax.set_xlabel("Site index  j        (height = 120 j / 14)",labelpad=8,color=gray)
ax.text(6.1,3e6,"Omitted sites separate the pair",color=warm,weight="bold",size=10)
ax.text(6.1,1e-4,"Paid sites admit a common reply",color=teal,weight="bold",size=10)
txt(.664,.411,"TRUE FIELD SHARES",10,gray,True)
for x,t in zip([.664,.756,.86],["Field","Mixture A","Mixture B"]):
    txt(x,.361,t,10,gray,True)
for i,d in enumerate(bank[tag]["groups"]):
    y=.314-.044*i
    txt(.664,y,str(-d),11)
    for z,xx in zip(w["mass_numerators"],[.756,.86]):
        txt(xx,y,f'{z[i]/w["denominator"]:.4%}',11,ink,i==0)
txt(.664,.158,"Field -599 differs by 2,585 ppm.",11,warm,True)
txt(.664,.116,"Both cannot be estimated to 1 ppm",10,gray)
txt(.664,.087,"from the same eleven replies.",10,gray)
txt(.055,.036,"The pair changes with the chosen subset. The common reply at each site stays fixed across all subsets. Bounds assume the calibrated family.",9.6,gray)
buf=BytesIO()
fig.savefig(buf,format="png",dpi=118)
file=HERE/"menu.png"
if sys.argv[1:]==["--record"]:
    with file.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:]!=["--check"] or file.read_bytes()!=buf.getvalue():
    raise ValueError("chart drift")
