"""Render the cross-reader grade and the live controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh plot297.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

from io import BytesIO
import json
import sys
from math import log10
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

s = json.loads(Path("score297.json").read_bytes())
rows = s["scores"]
design = json.loads(Path("checks297.json").read_bytes())["designs"][-1]
n = len(rows)
paper,ink,muted,rule = "#F9F8F3","#122C40","#536779","#D2DBDF"
teal,blue,red = "#00766C","#4154BE","#B04123"
im = Image.new("RGB",(2780,1730),paper)
g = ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,anchor="lm"):
    f = "/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(f,2*n),anchor=anchor)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


def dot(x,y,c,r=5):
    g.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c)


text(50,37,"COMPASS    /    STUDY 297       +       PICARD SPECTRUM      58.25 - 60.25",15,teal,True)
text(50,88,"Recovering an interior prime from the remaining wave",36,ink,True)
text(50,131,"5 + 2i     /     Norm 29     /     All multiples and conjugates withheld     /     Separate searches for the spectrum",18,muted)
line(50,166,1340,166)
text(50,203,"Both weights across "+str(n)+" candidates",22,ink,True)
text(50,237,"Each segment joins two predictions for one wave.",16,muted)
for j,c in enumerate([teal,blue]):
    dot(65+155*j,276,c,6)
    text(80+155*j,276,["Plus branch","Minus branch"][j],15,c,True)
for i in range(-2,3):
    y = 465-72*i
    line(97,y,654,y,muted if i==0 else rule)
    text(80,y,str(i),15,muted,False,"rm")
for i,row in enumerate(rows):
    x = 112+525*i/(n-1)
    a,b = [465-72*v for v in row["values"][:2]]
    line(x,a,x,b,"#AEBEC9",2)
    dot(x-2,a,teal,5)
    dot(x+2,b,blue,5)
    if i%2==0:
        text(x,635,str(i+1),14,muted,False,"mm")
text(376,670,"Candidate in spectral order",15,muted,False,"mm")
text(728,203,"Agreement and controls",22,ink,True)
text(728,237,"One dot per level. Smaller errors sit farther left.",16,muted)
cmap = lambda val: 755+(log10(max(1e-13,val))+13)*38
for power in [-13,-10,-7,-4,-1,2]:
    x = cmap(10**power)
    line(x,312,x,618)
    text(x,639,"1e"+str(power),14,muted,False,"mm")
x = cmap(1e-5)
line(x,306,x,618,ink,2)
text(x,278,"Tolerance  1e-5",15,ink,True,"mm")
for j,(label,key,c) in enumerate([("Forecast","branch",teal),("Reversed equations","reverse",red),
                                  ("Next level","shift",red),("Zero weights","zero",red)]):
    y = 350+76*j
    line(755,y,1325,y)
    text(759,y-27,label,16,c,True)
    for i,row in enumerate(rows):
        dot(cmap(row[key]),y+6*((i%3)-1),c,4)
text(1040,670,"Absolute error in the pair of weights",15,muted,False,"mm")
g.rounded_rectangle((100,1424,2680,1646),radius=20,fill="#E3EFEC")
text(75,744,str(sum(r["passed"] for r in rows))+" / "+str(n)+" passed all checks",20,teal,True)
text(75,786,"At radius 29, the reader retained %d directions among 23 missing modes. Three selected coordinates were tested."%
     min(x["rank"] for x in design["records"]),17,ink)
text(575,744,"Worst forecast error %.2e"%max(r["branch"] for r in rows),18,ink,True)
buf = BytesIO()
im.save(buf,format="PNG")
path = Path("HOLE297.png")
if sys.argv[1:]==["--write"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:]!=["--check"]:
    raise ValueError("mode")
if path.read_bytes()!=buf.getvalue():
    raise ValueError("replay")
