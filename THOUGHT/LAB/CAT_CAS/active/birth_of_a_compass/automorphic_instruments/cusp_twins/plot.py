"""Why both ends matter.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,need,load,save
from flint import arb as R,acb as C,ctx
from math import isqrt,gcd,prod
ctx.prec=245
ctx.threads=1
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
im=Image.new("RGB",(2820,1750),"#F7F7F3")
pen=ImageDraw.Draw(im)
ink="#122F45"
muted="#486174"
colors=["#116D71","#AE4420","#6345A6"]
line="#DFE8E9"
@lru_cache(None)
def font(n,b):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf",2*n)
def txt(x,y,s,n=16,c=ink,b=False,a="lm"):
    pen.text((x*2,y*2),str(s),font=font(n,b),fill=c,anchor=a)
def rect(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def dot(x,y,w,c):
    pen.ellipse(((x-w)*2,(y-w)*2,(x+w)*2,(y+w)*2),fill=c)

teal,red,violet=colors
txt(44,42,"PRIMON     /     GLOBAL COMPATIBILITY",16,teal,True)
txt(1364,42,"SPATIAL WAVES     \u2022     28 MATCHED PAIRS",16,muted,True,"rm")
txt(42,102,"Can a missing prime look like a different wave?",43,ink,True)
txt(44,154,"Erasing a prime and twisting a wave can leave the same decay rate, weight and missing multiples.",20,muted)
rect(44,200,616,384,"white")
rect(682,200,684,384,"white")
txt(68,235,"How many of the 56 records separate?",23,ink,True)
rows=load("grade")["records"]
for j,title in enumerate(["Decay and weight","Add the leading sign","Add absolute brightness"]):
    y=291+91*j
    count=len({(r["scale"],r["k"],r["lead"] if j else None,r["m"] if j==2 and not r["twist"] else 1) for r in rows})
    txt(70,y,title,18,muted)
    txt(632,y,str(count)+" / 56",19,ink,True,"rm")
    rect(70,y+23,560,20,line)
    rect(70,y+23,count*10,20,[muted,violet,teal][j])
txt(708,235,"Without brightness, measure the shape",23,ink,True)
txt(708,282,"Reciprocal coefficients for two level-11 relatives",17,muted)
rivals=load("evidence")["rivals"]
for j,label in enumerate(["Index 2","Index 4","Index 8"]):
    txt(1009+j*130,342,label,17,muted,True,"mm")
for j,(m,P,title) in enumerate([(1,2,"Prime 2 erased"),(5,1,"Intact twist by 5")]):
    row=next(r for r in rivals if r[1:3]==[m,P])
    y=405+j*78
    txt(709,y,title,19,ink,True)
    for i,val in enumerate(row[3:]):
        x=1009+i*130
        rect(x-54,y-30,108,60,line if i<2 else [red,teal][j])
        txt(x,y,str(val).replace("-","\u2212"),25,ink if i<2 else "white",True,"mm")
txt(708,550,"A larger local model can match all three readings.",17,muted)
rect(44,616,1322,211,ink)
txt(71,657,"WHAT CHANGES WHEN THE COMPASS SEES BOTH ENDS OF THE WAVE?",16,"#99DFD2",True)
res=load("two_views")
for j,(value,caption) in enumerate([(res["prime"],"losses visible at the prime"),(res["square"],"first visible at its square"),(res["changed"],"nonzero terms restored"),(str(res["records"])+"/96","correct prefixes through 49")]):
    x=71+j*322
    txt(x,721,value,36,"white",True)
    txt(x,780,caption,17,"#DFEFF7")
txt(44,853,"Same source family with repeated controls. Two-view recovery assumes a reciprocal law. The local example compares only 2, 4 and 8.",15,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("CHART.png").read_bytes(),"plot drift")
else:
    with open("CHART.png","xb") as f:
        f.write(out.getvalue())
