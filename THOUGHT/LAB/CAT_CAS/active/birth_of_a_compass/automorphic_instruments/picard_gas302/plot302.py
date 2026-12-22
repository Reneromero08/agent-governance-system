"""Chart blinded angular predictions against independent shell measurements.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
import json,sys
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont

from math import ceil,log10
data=json.loads(Path("score302.json").read_bytes())
rows=data["cases"]
s=data["summary"]
paper,ink,muted,rule="#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red="#007569","#3C569D","#A83E25"
im=Image.new("RGB",(2920,2060),paper)
g=ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,a="lm"):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(path,2*n),anchor=a)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


text(46,43,"COMPASS    /    STUDY 302       +       ANGULAR PRIMON GAS",16,teal,True)
text(46,103,"Can one rule predict three missing frequencies?",43,ink,True)
text(46,158,f"{s['correct']} of {s['union']} candidate levels met the error and grid checks in both angular channels.",22,muted)
line(46,199,1410,199)
text(46,243,"Forecast versus second reconstruction",23,ink,True)
text(739,243,"Worst error across both reconstructions",23,ink,True)
points=[(x["second"][i],x["forecast"][i],t) for r in rows for t,x in enumerate(r["channels"]) for i in range(3)]
limit=max(1,ceil(max(abs(z) for a,b,t in points for z in (a,b))/2))*2
def coord(v):
    return int(v*223/limit)
for j in range(-2,3):
    d=coord(j*limit/2)
    line(353+d,304,353+d,750)
    line(130,527-d,576,527-d)
    text(353+d,775,str(j*limit//2),15,muted,False,"mm")
    text(117,527-d,str(j*limit//2),15,muted,False,"rm")
line(130,750,576,304,muted,2)
for a,b,t in points:
    x=353+coord(a)
    y=527-coord(b)
    if t:
        g.ellipse((2*x-9,2*y-9,2*x+9,2*y+9),outline=blue,width=3)
    else:
        g.ellipse((2*x-5,2*y-5,2*x+5,2*y+5),fill=teal)
text(130,285,"Predicted",15,muted)
text(353,816,"Observed shell coefficient",17,ink,False,"mm")
text(739,293,"\u25cf  n = 4    Calibration channel",17,teal,True)
text(1062,293,"\u25cb  n = 12    Unseen channel",17,blue,True)
prices=[[max(r["channels"][t]["errors"][i] for r in rows) for t in range(2)] for i in range(3)]
lo=min(-6,int(log10(max(min(map(min,prices)),1e-16)))-1)
hi=max(-3,ceil(log10(max(map(max,prices)))))
def xaxis(x):
    return 910+int(365*(x-lo)/(hi-lo))
for j in range(lo,hi+1):
    x=xaxis(j)
    line(x,348,x,697,red if j==-4 else rule,2 if j==-4 else 1)
    if j%2==0 or j==hi and (hi-1)%2:
        text(x,720,"1e"+str(j),14,red if j==-4 else muted,False,"mm")
for i,label in enumerate(("17 \u00d7 29","5 \u00d7 13 \u00d7 17","5 \u00d7 17 \u00d7 29")):
    text(739,403+114*i,label,19,ink,True)
    for t,color in enumerate((teal,blue)):
        v=prices[i][t]
        y=385+114*i+36*t
        x=xaxis(log10(max(1e-16,v)))
        line(910,y,x,y,color,5)
        text(1400,y,f"{v:.2e}",16,color,True,"rm")
text(739,774,"Red line marks the fixed 0.0001 error limit.",17,red,True)
text(739,813,"Smaller errors sit farther left on the logarithmic scale.",16,muted)
line(46,850,1410,850)
for x,k,lab in [(47,"correct","Discovered rule"),(407,"direct","Direct formula"),(768,"product","Independent primes"),(1127,"shifted","Shifted levels")]:
    text(x,896,lab,17,muted,True)
    text(x,944,f"{s[k]} / {s['union']}",29,teal if k in ("correct","direct") else ink,True)
text(46,995,"Finite filtered sums from numerical Picard fits. All three targets were withheld from fresh samples. Levels can share the same model errors.",16,muted)
buf=BytesIO()
im.resize((1460,1030),Image.Resampling.LANCZOS).save(buf,format="PNG")
out=Path("GAS302.png")
if sys.argv[1:]==["--write"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
if sys.argv[1:] not in (["--write"],["--check"]) or out.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
