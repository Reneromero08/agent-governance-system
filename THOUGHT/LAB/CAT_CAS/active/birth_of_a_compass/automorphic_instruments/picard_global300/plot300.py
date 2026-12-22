"""Compare the three costs and draw their predicted triangles.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
import json,sys
from pathlib import Path
from io import BytesIO
from math import sqrt
from PIL import Image,ImageDraw,ImageFont

rows=json.loads(Path("triangle300.json").read_bytes())["rows"]
summary=json.loads(Path("score300.json").read_bytes())["summary"]
paper,ink,muted,rule="#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red="#007569","#3C569D","#A83E25"
colors=[teal,blue,red]
names=["2+i","3+2i","4+i"]
im=Image.new("RGB",(2920,2060),paper)
g=ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,a="lm"):
    path="/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(path,2*n),anchor=a)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


def tri(z,y):
    a,b,c=map(sqrt,z["first"])
    u=(a*a+c*c-b*b)/(2*a)
    v=sqrt(max(0,c*c-u*u))
    lo,hi=min(0,u),max(a,u)
    s=min(301/(hi-lo),124/v)
    x=1130-s*(lo+hi)/2
    y+=v*s/2
    pts=[(x,y),(x+a*s,y),(x+u*s,y-v*s)]
    for j in range(3):
        line(*pts[j],*pts[(j+1)%3],colors[j],5)
    for x,y in pts:
        g.ellipse((2*x-6,2*y-6,2*x+6,2*y+6),fill=ink)


text(45,40,"COMPASS    /    STUDY 300       +       PICARD SPECTRUM    64.30 TO 65.80",16,teal,True)
text(43,95,"Which prime can switch branches most quietly?",38,ink,True)
text(45,148,"The learner predicted the cheapest reversal on %d of %d matched levels across three coordinate frames."%
     (summary["hits"][0],summary["matched"]),21,ink)
line(45,181,1415,181)
text(46,218,"Cost of reversing one prime",22,ink,True)
text(46,256,"Smaller means harder to detect. The smallest value in each row is shaded.",16,muted)
text(115,302,"LEVEL r",15,muted,True,"mm")
for j,n in enumerate(names):
    text(305+j*148,302,n,18,colors[j],True,"mm")
text(764,302,"PREDICTED",15,muted,True,"mm")
dy=554/len(rows)
for i,z in enumerate(rows):
    y=328+(i+.5)*dy
    line(46,y-dy/2,838,y-dy/2)
    text(115,y,"%.6f"%z["r"],16,ink,False,"mm")
    for j,num in enumerate(z["first"]):
        x=305+j*148
        if j==z["weakest"]:
            g.rounded_rectangle((2*x-127,2*y-27,2*x+127,2*y+27),radius=9,fill=colors[j])
        text(x,y,"%.5g"%num,16,"white" if j==z["weakest"] else ink,j==z["weakest"],"mm")
    j=z["pred"].index(min(z["pred"]))
    text(764,y,names[j],17,colors[j],True,"mm")
line(874,207,874,883)
text(912,218,"Why a triangle?",22,ink,True)
text(912,258,"Each side is proportional to the square root",17,muted)
text(912,283,"of the cost in its matching color.",17,muted)
for j,z in enumerate([min(rows,key=lambda z:min(z["first"])),max(rows,key=lambda z:min(z["first"])/max(z["first"]))]):
    y=344+278*j
    text(912,y,"r = %.6f"%z["r"],17,ink,True)
    tri(z,y+105)
    text(912,y+208,["One reversal is unusually hard to detect.","All three reversals have similar costs."][j],17,muted)
line(45,918,1415,918)
text(45,952,"Costs use the independently reconstructed even partner and the learned odd equations, normalized to unit maximum curvature.",16,ink)
text(45,987,"The table shows the first grid pair in the original frame. The headline requires agreement across all frames and resolution pairs.",16,muted)
buf=BytesIO()
im.resize((1460,1030),Image.Resampling.LANCZOS).save(buf,format="PNG")
out=Path("GLOBAL300.png")
if sys.argv[1:]==["--write"]:
    with out.open("xb") as f:
        f.write(buf.getvalue())
if sys.argv[1:] not in (["--write"],["--check"]) or out.read_bytes()!=buf.getvalue():
    raise ValueError("plot replay")
