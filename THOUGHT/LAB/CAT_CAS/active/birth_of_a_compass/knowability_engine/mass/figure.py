"""Raw-tape example in the calibrated complex plane with error budgets.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B figure.py
"""
import json
import sys
from pathlib import Path
from io import BytesIO
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle

here=Path(__file__).resolve().parent


def load(name):
    return json.loads((here/(name+".json")).read_text())


plan,left,grade=map(load,("schedule","left","grade"))
sites=plan["sites"]
ink,teal,rust,gray,pale="#152e48","#006b65","#b43a19","#435c70","#e7eef3"
fig=plt.figure(figsize=(14,8.5),facecolor="white")
mp.mp.dps=50


def label(x,y,s,size=11,c=ink,bold=False,align="left"):
    fig.text(x,y,s,fontsize=size,ha=align,va="center",color=c,
             fontweight="bold" if bold else "normal")


def point(packet,k):
    e,a,b=left[packet][k]
    s=mp.mpc(28.5,2*mp.pi*65536*sites[k]/255)
    correction=(4*mp.pi**2/65536)**(s-mp.mpf('.5'))*mp.gamma(1-s)/mp.gamma(s)
    return complex(correction*mp.mpc(a,b)*mp.power(2,e-32))


label(.045,.95,"KNOWABILITY ENGINE     /     E14       +       COMPLEX FIELD MEASUREMENTS",10.6,teal,True)
label(.045,.886,"The first reading agrees. Phase reveals the mixture.",23.5,ink,True)
label(.045,.827,"A single field and a blend of two others give the same recorded real value. The second site separates them.",13,gray)
ax=fig.add_axes([.055,.285,.374,.472])
ax.set_aspect("equal")
ax.add_patch(Circle((0,0),1,facecolor="#f6f9fa",edgecolor="#abbecb",linestyle="--",lw=1.2))
ax.axhline(0,lw=.9,color="#bbcad4")
ax.axvline(0,lw=.9,color="#bbcad4")
ax.set(xlim=(-1.24,1.31),ylim=(-1.17,1.17),xticks=[],yticks=[])
for spine in ax.spines.values():
    spine.set_visible(False)
for z,tag,c,tx,ty,ha in [(point(0,0),"Both at site 0",ink,1.20,.18,"right"),
                         (point(0,1),"Blend at site 32",rust,-1.22,.91,"left"),
                         (point(1,1),"Single at site 32",teal,1.23,-.91,"right")]:
    ax.annotate("",xy=(z.real,z.imag),xytext=(0,0),
                arrowprops=dict(arrowstyle="-|>",color=c,linewidth=2.7,mutation_scale=14))
    ax.text(tx,ty,tag,color=c,fontsize=11,ha=ha,va="center",fontweight="bold")
ax.text(-1.2,.055,"Real",color=gray,fontsize=9)
ax.text(.045,1.055,"Imaginary",color=gray,fontsize=9)
label(.055,.277,"Coordinates after the public gamma correction",10.8,gray)
label(.49,.735,"How much landed in each field?",15,ink,True)
label(.49,.683,"Reconstructed shares from the same 40 sites",11.4,gray)
for x,h in [(.49,"Input"),(.714,"-65,419"),(.824,"-65,551"),(.941,"-65,651")]:
    label(x,.615,h,10.6,gray,True,"left" if x<.5 else "right")
for row,(name,i,c) in enumerate([("Single",1,teal),("Blend",0,rust),("1 / 4,096 swap",2,ink)]):
    y=.561-row*.059
    label(.49,y,name,11,c,True)
    for xv,w in zip([.714,.824,.941],grade["trials"][i]["estimated"]):
        val=round(w/grade["output_scale"]*100,4)
        label(xv,y,f"{val or 0:.4f}%",11,ink,False,"right")
label(.49,.365,"Guaranteed error per share",12,ink,True)
for (xv,cap,item) in [(.49,"40 chosen",plan["path"][-1]),(.648,"40 even",plan["baseline"]),(.80,"128 sites",plan["full"])]:
    label(xv,.314,f"{item['bound_e15']/1e9:.4f} ppm",13,teal if xv<.5 else ink,True)
    label(xv,.273,cap,10.5,gray)
fig.add_artist(Rectangle((.045,.049),.908,.156,facecolor="#f1f5f7",
                         edgecolor="none",zorder=-2,transform=fig.transFigure))
label(.06,.171,"Chosen heights",11.1,ink,True)
label(.218,.171,"Each mark is one possible site. Dark marks were chosen before seeing a wave.",10.7,gray)
for j in range(128):
    hot=j in sites
    fig.add_artist(Rectangle((.063+.878*j/127,.117-(.014 if hot else .006)),.00245,.028 if hot else .012,
                             facecolor=teal if hot else "#bfcfd8",edgecolor="none",transform=fig.transFigure))
label(.062,.076,"0",9.6,gray)
label(.94,.076,"127",9.6,gray,False,"right")
label(.50,.076,"Height index j",9.6,gray,False,"center")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=118)
path=here/"phase.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:] or path.read_bytes()!=buf.getvalue():
    raise ValueError("diagram mismatch")
