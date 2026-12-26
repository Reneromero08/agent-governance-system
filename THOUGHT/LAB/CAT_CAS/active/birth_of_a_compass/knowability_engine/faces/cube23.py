"""A two-coordinate section of the feasible cube and its entropy counts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from io import BytesIO
import sys
from math import log2
from ledger23 import HERE,read,need
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

panel=read("boundary")["panels"][1]
item,=[t for t in panel["rows"] if t["label"]=="flat"]
m=item["support_bits"]
step=F(item["step"])
need(m==139 and item["mandatory"]==8,"example")
ink="#132a42"
slate="#415b73"
teal="#007363"
orange="#b9441c"
purple="#5942aa"
fog="#eef4f8"
fig=plt.figure(figsize=(13,7.3),facecolor="white")


def txt(x,y,s,size=11,color=ink,b=False):
    fig.text(x,y,s,fontsize=size,color=color,va="center",weight="bold" if b else "normal")


def bar(x,y,w,h,color):
    fig.patches.append(Rectangle((x,y),w,h,transform=fig.transFigure,fc=color,lw=0,zorder=-2))


txt(.048,.934,"THE GEOMETRY OF KNOWABILITY     /     E23     +     PANEL B     /     NO MINIMUM WEIGHT",10,teal,True)
txt(.048,.856,"One reading leaves a 139-dimensional cube of choices",24,ink,True)
txt(.048,.789,"Eight modes must be present. Every subset of the other 139 fits the same measured packet at the stated precision.",12,slate)
bar(.047,.741,.9,.002,ink)
txt(.048,.687,"Two of the optional modes",14,ink,True)
txt(.048,.639,"All four corners and the interior fit.",11,slate)
a=fig.add_axes([.135,.255,.199,.355])
a.set(xlim=(-.13,1.13),ylim=(-.13,1.13))
a.add_patch(Rectangle((0,0),1,1,facecolor="#d6eee8",edgecolor=teal,lw=2))
for t in (.25,.5,.75):
    a.plot([t,t],[0,1],color="white",lw=1.8)
    a.plot([0,1],[t,t],color="white",lw=1.8)
for u,v,l in [(0,0,"Neither"),(0,1,"B only"),(1,0,"A only"),(1,1,"Both")]:
    a.scatter(u,v,s=112,facecolor=ink,edgecolor="white",lw=1.6,zorder=5)
    a.text(u+(.105 if u else -.105),v,l,fontsize=11,color=ink,clip_on=False,
           ha="left" if u else "right",va="center",weight="bold")
a.text(.5,.56,"Same record",ha="center",va="center",color=teal,fontsize=13,weight="bold")
a.text(.5,.43,"within error",ha="center",va="center",color=teal,fontsize=10)
a.set_axis_off()
txt(.048,.219,r"Each axis adds between zero and $2^{-41}/139$ in weight.",10,slate)
txt(.048,.178,"The original eight weights shrink proportionally.",10,slate)
bar(.452,.163,.0012,.531,fog)
txt(.49,.687,"Three questions about that one record",14,ink,True)
for i,(num,title,sub,c) in enumerate([
    (r"$2^{139}$","Which modes are present?","139 bits of remaining uncertainty",purple),
    (str(item["size_count"]),"How many modes are present?",f'8 through 147 modes, or {log2(m+1):.2f} bits',orange),
    (r"$<3.65\!\times\!10^{-7}$","How far apart can linear answers be?",r"Maximum answer gap for any $|c_i|\leq 1$",teal)]):
    y=.564-i*.152
    txt(.49,y,num,17 if i==2 else 23,c,True)
    txt(.638,y+.021,title,11,ink,True)
    txt(.638,y-.023,sub,10,slate)
    if i<2:
        bar(.49,y-.078,.454,.002,fog)
bar(.047,.052,.898,.066,fog)
txt(.064,.085,r"With a minimum active weight of $1/512$, the calibrated left bank fixes the active set. The 139 bits then fall to zero.",11,ink,True)
buf=BytesIO()
fig.savefig(buf,format="png",dpi=145,metadata={"Software":"E23"})
path=HERE/"cube.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and path.read_bytes()==buf.getvalue(),"figure drift")
print("cube verified")
