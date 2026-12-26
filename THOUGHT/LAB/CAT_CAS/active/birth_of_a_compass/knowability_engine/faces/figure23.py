"""Draw the rank obstruction and the difference between two entropies.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from io import BytesIO
import sys
from math import cos,pi
from ledger23 import HERE,need,read
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ink="#112c44"
gray="#475d72"
teal="#067366"
amber="#b74219"
indigo="#5140ac"
pale="#edf3f8"
fig=plt.figure(figsize=(14,8.8),facecolor="white")


def text(x,y,s,size=11,color=ink,b=False,align="left"):
    fig.text(x,y,s,va="center",ha=align,fontsize=size,color=color,
             weight="bold" if b else "normal")


def rect(x,y,w,h,color):
    fig.patches.append(Rectangle((x,y),w,h,transform=fig.transFigure,
                                 facecolor=color,edgecolor="none",zorder=-1))


b=read("grades")["panels"][1]
rows={r["label"]:r for r in b["rows"] if r["kind"]=="valid"}
truth=read("private")["panels"][1]
v=read("structure")["panels"][1][1]
(k1,k2)=v["kernels"][0]
n=next(r["n"] for r in truth["logs"] if r["d"]==k1[0])
h=2*n+1
z=[cos(2*pi*k1[1]*j/h)-cos(2*pi*k2[1]*j/h) for j in range(1,n+1)]
need(len(z)==34 and abs(sum(z))<1e-12,"contrast")
text(.052,.944,"PRIMON    /    E23       +       PANEL B     \u00b7     147 MODES",10,teal,True)
text(.052,.884,"Two different faces give the same rank",27,ink,True)
text(.052,.831,"The right bank of 224 primes misses a contrast. A calibrated left bank can still read the difference.",14,gray)
rect(.052,.795,.895,.002,ink)
text(.052,.744,"01    The hidden direction",15,ink,True)
text(.052,.701,"Each bar is one mode of the field with discriminant \u22123119.",11,gray)
ax=fig.add_axes([.079,.493,.387,.163])
ax.bar(range(1,n+1),z,color=[teal if t>0 else amber for t in z],width=.79)
ax.axhline(0,color=ink,lw=1)
ax.set(xlim=(0,n+1),xticks=[1,5,10,15,20,25,30,34],yticks=[-2,0,2],ylim=(-2.1,2.1))
ax.tick_params(colors=gray,length=0,pad=6)
for s in ax.spines.values():
    s.set_visible(False)
text(.052,.42,r"$z_j = \cos(2\pi\cdot 9j/69)-\cos(2\pi\cdot 34j/69)$",13,ink)
text(.052,.374,"Move weight along these bars and every right-bank",11,gray)
text(.052,.345,"answer stays fixed. The changes sum to zero.",11,gray)
rect(.505,.339,.001,.417,pale)
text(.54,.744,"02    What the reader can certify",15,ink,True)
text(.54,.701,"The two packets have different readings and equal ranks.",11,gray)
rect(.54,.593,.403,.06,pale)
for x,t in zip([.582,.68,.784,.898],["Modes","Rank","Blind range","Calibrated"]):
    text(x,.623,t,10,gray,True,"center")
for y,l in zip([.548,.478],["k146","k147"]):
    r=rows[l]
    for x,t,c in zip([.582,.68,.784,.898],[r["k"],r["rank"],str(r["lower"])+"\u2013"+str(r["upper"]),r["calibrated"]["count"]],[ink,amber,amber,teal]):
        text(x,y,str(t),15,c,True,"center")
rect(.54,.44,.403,.002,pale)
text(.54,.395,"Rank loses one exactly when all 34 modes participate.",11,ink)
text(.54,.351,"The calibrated count assumes each active weight \u2265 1/512.",10,gray)
rect(.052,.083,.893,.213,pale)
text(.071,.251,"03    Same eight modes, different entropy",14,ink,True)
for x,l,c,title in [(.071,"flat",teal,"Equal weights"),(.33,"peaked",indigo,"One weight of 75%")]:
    a=rows[l]
    w=truth["recipes"][a["index"]]["w"]
    for j,t in enumerate(w):
        rect(x+.013*j,.124,.01,.116*t/sum(w),c)
    text(x+.116,.19,title,10,gray)
    text(x+.116,.145,f'{a["actual_H2"]:.3f} bits',13,c,True)
text(.62,.211,"Both points lie on a 7-dimensional face.",11,ink,True)
text(.62,.166,"Without a weight floor, either observation",11,gray)
text(.62,.133,f'permits 8 to 147 modes \u2014 {rows["flat"]["H0_at_least"]:.2f} bits of uncertainty.',11,gray)
text(.052,.044,"Bars below show weights and collision entropy. Remaining uncertainty counts feasible support sizes at the recorded precision.",10,gray)
buf=BytesIO()
fig.savefig(buf,format="png",dpi=140,metadata={"Software":"E23"})
dest=HERE/"faces.png"
if sys.argv[1:]==["--record"]:
    with dest.open("xb") as f:
        f.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and dest.read_bytes()==buf.getvalue(),"figure")
print("figure verified")
