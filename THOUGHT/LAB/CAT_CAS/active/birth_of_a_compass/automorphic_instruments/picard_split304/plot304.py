"""Show model signatures for the closest pair and the costs of both sensors.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify304.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover measurements that break square-free branch ambiguity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new repeated-prime shells on the 18 Study 302 locations
OFF-FRAME: finite Hecke mixture identifiability and numerical Picard transfer
"""
import json,sys
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont

from math import log10
plan=json.loads(Path("design304.json").read_bytes())
data=json.loads(Path("score304.json").read_bytes())
summary=data["summary"]
rows=data["cases"]
i=next(i for i,t in enumerate(plan["prior"]) if t["packet"]==14)
case=next(r for r in rows if r["index"]==i)
paper,ink,muted,rule="#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red="#007569","#3C569D","#A83E25"
im=Image.new("RGB",(2920,2060),paper)
g=ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,a="lm"):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(path,2*n),anchor=a)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


text(46,42,"COMPASS    /    STUDY 304       +       PICARD SPECTRUM",16,teal,True)
text(46,98,"Two readings separate nine possible branch patterns",42,ink,True)
text(46,155,"A split can hide in every product of distinct primes. Using each of two primes twice makes it visible.",21,muted)
line(46,198,1410,198)
text(46,241,"Predicted shifts on the hardest case",24,ink,True)
text(46,283,"Packet 14   /   M shifts the mean   /   D shifts the half-gap",17,muted)
t,u=[r["table"][i] for r in plan["readings"][:2]]
xy=lambda x,y:(185+30000*x,534-3200*y)
line(105,534,746,534,muted)
line(185,340,185,860,muted)
for y in [-.09,-.06,-.03,.03,.06]:
    b=xy(0,y)[1]
    line(177,b,193,b,muted)
    text(155,b,f"{y:+.2f}",15,muted,False,"rm")
for x in [.005,.010,.015]:
    a=xy(x,0)[0]
    line(a,527,a,541,muted)
    text(a,563,f"{x:.3f}",14,muted,False,"mm")
for j,label in enumerate(plan["labels"]):
    x,y=xy(t[j]-t[0],u[j]-u[0])
    color=ink if j==0 else teal if j in [1,2,7,8] else blue
    g.ellipse((2*x-12,2*y-12,2*x+12,2*y+12),fill=color)
    if j in [1,2,7,8]:
        text(x,y-29,label,16,color,True,"mm")
    else:
        text(x+24,y if j else y+34,label if j else "Unsplit",16,color,True)
text(410,378,"Vertical shift",16,blue,True)
text(410,412,"(13 \u00d7 17)\u00b2   /   n = 0",18,ink)
text(410,663,"Horizontal shift",16,teal,True)
text(410,697,"(5 \u00d7 29)\u00b2   /   n = 4",18,ink)
text(410,772,"Measured on both grids",16,muted)
text(410,808,"Unsplit" if case["selected"]["matches"]==[0] else str(case["selected"]["matches"]),22,ink,True)
line(775,227,775,864)
text(815,241,"How much separation remains?",23,ink,True)
text(815,286,"Smallest gap across all 18 levels",17,muted)
search=plan["search"]
for j,(name,v) in enumerate([("Required gap",.0002),("Two readings",search["best"]),("Four readings",search["direct"])]):
    y=346+80*j
    text(815,y,name,17,ink,True)
    text(1398,y,f"{v:.7f}",17,ink,True,"rm")
    line(815,y+30,1398,y+30,rule,6)
    line(815,y+30,815+567*log10(1+v/.0001)/log10(1+search["direct"]/.0001),y+30,[red,teal,blue][j],6)
text(815,589,"Logarithmic scale with a 0.0001 offset",14,muted)
line(815,626,1409,626)
text(815,671,"Observed levels",22,ink,True)
for j,(label,num) in enumerate([("Unsplit model",summary["counts"][0]),("Any tested split",sum(summary["counts"][1:])),("Shifted control",summary["shifted"])]):
    y=730+52*j
    text(815,y,label,19,muted)
    text(1400,y,f"{num} / 18",19,teal if j==0 else ink,True,"rm")
line(46,891,1410,891)
text(46,934,"Each alternative adds an independent \u00b11/8 change at one prime. The plotted points are model predictions, relative to the unsplit case.",16,ink)
text(46,976,"Two high-frequency readings cost more to reconstruct than four low-frequency readings. Smaller or more general splits may escape detection.",16,muted)
buf=BytesIO()
im.resize((1460,1030),Image.Resampling.LANCZOS).save(buf,format="PNG")
out=Path("SPLIT304.png")
if sys.argv[1:]==["--write"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
if sys.argv[1:] not in (["--write"],["--check"]) or out.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
