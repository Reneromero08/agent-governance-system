"""Separate the sealed budget from the failed location test.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import json,sys
from pathlib import Path
from io import BytesIO
from math import log10,floor,ceil
from PIL import Image,ImageDraw,ImageFont

s=json.loads(Path("stop299.json").read_bytes())
rows=s["rows"]
b=json.loads(Path("budget299.json").read_bytes())["labels"]
paper,ink,muted,rule="#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red="#007569","#3C569D","#A83E25"
im=Image.new("RGB",(2940,2030),paper)
g=ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,a="lm"):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(path,2*n),anchor=a)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


def point(x,y,col,square):
    shape=g.rectangle if square else g.ellipse
    shape((2*x-11,2*y-11,2*x+11,2*y+11),fill=col)


text(48,43,"COMPASS    /    STUDY 299      +      PICARD SPECTRUM    62.30 \u2264 r < 64.30",16,teal,True)
text(46,96,"One candidate broke the three-way check",38,ink,True)
text(49,151,"The masked and singular-value searches found 21 candidates. The full contour search found 20.",20,ink)
line(48,189,1422,189)
text(48,230,"01   Before any wave",22,blue,True)
text(756,230,"02   Independent coverage",22,teal,True)
text(49,271,"All 15 allowances exceeded the 0.00001 tolerance.",17,ink)
text(756,271,"The missing candidate has the weakest first anchor.",17,ink)
line(714,215,714,889)
def axis(v):
    return 151+37*(v+6)
for j in range(-6,5):
    x=axis(j)
    line(x,352,x,865,red if j==-5 else rule,2 if j==-5 else 1)
    exp=str(j).translate(str.maketrans("-0123456789","\u207b\u2070\xb9\xb2\xb3\u2074\u2075\u2076\u2077\u2078\u2079"))
    text(x,328,"10"+exp,14,red if j==-5 else muted,True,"mm")
text(83,328,"NORM",14,muted,True,"mm")
text(612,328,"ALLOWANCE",14,muted,True,"mm")
for i,row in enumerate(b):
    y=369+34*i
    x=axis(log10(row["budget"]))
    line(axis(-5),y,x,y,blue,3)
    point(x,y,blue,False)
    text(83,y,str(row["norm"]),16,ink,True,"mm")
    text(612,y,"%.2e"%row["budget"],16,ink,False,"mm")
text(817,328,"LEVEL r",14,muted,True,"mm")
text(1077,315,"FIRST ANCHOR SHARE",14,muted,True,"mm")
text(1366,328,"FOUND BY",14,muted,True,"mm")
for t in [0,.25,.5,.75,1]:
    x=903+341*t
    line(x,352,x,865)
    text(x,337,f"{t:.0%}",13,muted,False,"mm")
for i,z in enumerate(rows):
    y=364+24.45*i
    col=teal if z["matched"] else red
    if not z["matched"]:
        g.rectangle((1500,2*y-23,2845,2*y+23),fill="#FCE3D7")
    text(817,y,"%.6f"%z["r"],15,col,not z["matched"],"mm")
    x=903+341*z["fraction"][1]
    line(903,y,x,y,col,4)
    point(x,y,col,False)
    if not z["matched"]:
        text(930,y,"0.357%    \xb7    full search missed",15,red,True)
    text(1366,y,"3 of 3" if z["matched"] else "2 of 3",15,col,True,"mm")
line(48,907,1422,907)
text(48,942,"No accuracy score. The bars at left show forecasts only. The red line marks the tolerance.",18,red,True)
text(48,978,"At right, the share is the squared half-gap at 2+i divided by the sum for three retained primes, using the radius-29 fit.",16,muted)
buf=BytesIO()
im.resize((1470,1015),Image.Resampling.LANCZOS).save(buf,format="PNG")
out=Path("BUDGET299.png")
if sys.argv[1:]==["--write"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
if sys.argv[1:] not in (["--write"],["--check"]) or out.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
