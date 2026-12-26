"""Display actual certified field shares and what the selector missed.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
from io import BytesIO
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from records import ROOT,load,groups,H,require

ink,slate="#172c44","#415973"
teal,rust="#006f72","#b13f21"
pale="#edf4f6"
fig=plt.figure(figsize=(13.1,8.6),facecolor="white")


def label(x,y,s,n=11,col=ink,b=False,ha="left"):
    fig.text(x,y,s,fontsize=n,weight="bold" if b else "normal",color=col,ha=ha,va="center")


def rect(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=c,linewidth=0,transform=fig.transFigure,zorder=-2))


grade=load("grade")
cert=load("obstruction")["result"]
fields=load("waves")["fields"]
label(.05,.949,"KNOWABILITY ENGINE     /     E18     +     89 CLASS MODES",10,teal,True)
label(.05,.886,"Two disjoint mixtures give the same 29 complex readings",21,ink,True)
label(.05,.836,"Both have three active fields. Each allows a positive mixture of every mode in those fields. Their overlap survives exact measurement.",11,slate)
rect(.05,.715,.9,.082,pale)
for x,t,v in [(.065,"COMMON RECORD","29 heights, 58 real coordinates"),(.388,"AMBIGUITY","25 dimensions of shared replies"),(.713,"LARGEST SHARE GAP","39.55 percentage points")]:
    label(x,.77,t,9,teal,True)
    label(x,.739,v,11,ink,True)
label(.05,.662,"01   Field weights in a certified collision",13,ink,True)
label(.58,.662,"02   Decisions within the error target",13,ink,True)
ax=fig.add_axes([.059,.332,.462,.276])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,labelcolor=slate,pad=6,labelsize=9)
ax.set_ylim(0,.48)
ax.set_axisbelow(True)
ax.set_yticks([0,.1,.2,.3,.4],["0","10%","20%","30%","40%"])
ax.grid(axis="y",color="#dce5ed",lw=.65)
ax.set_xticks(range(7),[str(-d) for d in fields])
for key,col in (("x",teal),("y",rust)):
    v=cert[key]
    w=[sum(x for x,g in zip(v,groups) if g==i)/H for i in range(7)]
    ax.bar(range(7),w,width=.62,color=col)
    for i,y in enumerate(w):
        if y:
            ax.text(i,y+.012,f"{y:.2%}",ha="center",size=9,color=col,weight="bold")
label(.056,.26,"A    54 modes",11,teal,True)
label(.211,.26,"B    31 modes",11,rust,True)
label(.056,.214,"Field discriminants are shown below the bars.",10,slate)
label(.056,.181,"Correcting the stored weights by less than 7.14 \xd7 10\u207b\xb9\u2074 per",10,slate)
label(.056,.151,"mode suffices for equality on the full infinite series.",10,slate)
for x,s in ((.582,"READINGS"),(.797,"ORDINARY"),(.915,"RIVALS")):
    label(x,.599,s,9,slate,True,"left" if x<.7 else "center")
for i,tag in enumerate(("First 26","Adaptive 27","Fixed + height 108","Fixed + height 112","Fixed + height 116")):
    y=.549-i*.056
    if i==1:
        rect(.572,y-.023,.385,.046,pale)
    label(.583,y,tag,10.8,ink,i==1)
    for x,k in ((.797,"ordinary"),(.915,"controls")):
        r=grade[k]
        label(x,y,str(r["passed"][i])+" / "+str(r["n"]),11,teal if k=="ordinary" else rust,i==1,"center")
label(.583,.235,"All fixed endings tied on ordinary cases.",10,ink,True)
label(.583,.192,"The selector missed six avoidable cases. Two other",10,slate)
label(.583,.161,"inputs share the entire menu, in every possible order.",10,slate)
rect(.05,.042,.9,.073,ink)
label(.064,.079,"Real part 1.25    /    Heights 4, 8, \u2026, 116    /    Error below 1/8192 per field    /    Guarantees apply to this calibrated family and menu.",10,"white")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=122)
p=ROOT/"fields.png"
if sys.argv[1:]==["--record"]:
    with p.open("xb") as f:
        f.write(buf.getvalue())
else:
    require(sys.argv[1:]==["--check"] and p.read_bytes()==buf.getvalue(),"chart drift")
