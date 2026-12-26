"""Universal cuts and held-out answers in two arithmetic panels.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from archive import read,need,HERE
from io import BytesIO
from fractions import Fraction as F
import sys
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ink="#132c44"
slate="#476078"
pale="#ebf3f6"
teal="#007568"
red="#bd462d"
fig=plt.figure(figsize=(13.6,8.8),facecolor="white")


def text(x,y,s,n=11,c=ink,b=False,align="left"):
    fig.text(x,y,s,va="center",ha=align,fontsize=n,color=c,
             weight="bold" if b else "normal")


def rect(x,y,w,h,color):
    fig.patches.append(Rectangle((x,y),w,h,transform=fig.transFigure,
                                 facecolor=color,edgecolor="none",zorder=-1))


text(.05,.95,"PRIMON     /     KNOWABILITY ENGINE     +     E21",10,teal,True)
text(.05,.89,"What can you ask after the wave is gone?",24,ink,True)
text(.05,.833,"One recording per instrument and packet. Each square is a guaranteed answer or a certified collision for an entire family of mixtures.",11,slate)
data=read("verified21")["results"]
cuts=sorted(read("questions")["cuts"],key=lambda m:(abs(m.bit_count()-3),-m))
for p,results in enumerate(data):
    x=.05+p*.478
    text(x,.765,["A     105 waves","B     147 waves"][p],14,ink,True)
    dx=.00835
    def pos(i):
        return x+.121+i*dx+.006*(int(i>=10)+int(i>=25))
    for i,s in ((5,"3 vs 3"),(17.5,"2 vs 4"),(28,"1 vs 5")):
        text(pos(i),.717,s,9,slate,False,"center")
    for j,(name,label) in enumerate([("real","Real only"),("imag","Imaginary only"),("random","Random axis"),
                 ("principal","Learned axis"),("four","4 registers"),("five","5 registers"),("full","Full record")]):
        y=.674-.048*j
        if j in (3,5):
            rect(x-.006,y-.021,.431,.042,pale)
        text(x,y,label,10,ink,j in (3,5))
        misses=([v["mask"] for v in results["local"][name]["lost"]]
                if name not in ("four","five") else ([32] if name=="four" else []))
        for i,m in enumerate(cuts):
            rect(pos(i),y-.008,.0065,.016,red if m in misses else teal)
        text(x+.422,y,str(31-len(misses))+"/31",10,ink,True,"right")
rect(.05,.317,.011,.017,teal)
text(.069,.325,"Zero bits of answer ambiguity",10,teal,True)
rect(.336,.317,.011,.017,red)
text(.355,.325,"One bit remains possible",10,red,True)
text(.605,.325,"Same cut order in both panels",10,slate)
rect(.05,.284,.903,.002,pale)
text(.05,.24,"Where compression happens matters",14,ink,True)
text(.05,.191,"The local recorder keeps one projection at each height.",10,slate)
text(.05,.155,"Five running totals use both components before disposal.",10,slate)
text(.05,.119,"They retain every field split in 130 final payload bits.",10,ink,True)
results=read("grades")["panels"]
correct=sum(p["scores"]["five"]["correct"] for p in results)
n=sum(p["signed"] for p in results)
worst=max(float(F(p["max_error"])) for p in results)
text(.565,.24,"Questions asked on the same five totals",14,ink,True)
for i,(number,label) in enumerate([(f"{correct:,}","valid side decisions"),(f"{n:,}","new contrast evaluations"),
                                   (f"{worst:.2e}","worst observed contrast error")]):
    text(.57,.191-.036*i,number,11,teal,True)
    text(.674,.191-.036*i,label,10,slate)
rect(.05,.032,.903,.053,ink)
text(.063,.059,"All designs use the same 80 critical heights. Payload excludes the calibration table, field identities and working accumulators.",10,"white")
buf=BytesIO()
fig.savefig(buf,format="png",dpi=116)
path=HERE/"common.png"
if sys.argv[1:]==["--record"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
else:
    need(sys.argv[1:]==["--check"] and path.read_bytes()==buf.getvalue(),"figure drift")
