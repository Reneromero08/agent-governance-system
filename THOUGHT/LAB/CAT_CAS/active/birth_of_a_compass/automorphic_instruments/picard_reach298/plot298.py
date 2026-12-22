"""Show every recovery test and whether its band-wide forecast matched.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh plot298.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

from io import BytesIO
import json
import sys
from math import log10
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

s = json.loads(Path("overlap298.json").read_bytes())
labels = json.loads(Path("labels298.json").read_bytes())["labels"]
paper,ink,muted,rule = "#FAF9F5","#122C40","#4A6073","#D5DFE3"
teal,blue,red = "#007569","#3C569D","#9E3C29"
im = Image.new("RGB",(3030,2112),paper)
g = ImageDraw.Draw(im)


def text(x,y,t,n=16,c=ink,b=False,anchor="lm"):
    f = "/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf"
    g.text((2*x,2*y),t,fill=c,font=ImageFont.truetype(f,2*n),anchor=anchor)


def line(x,y,u,v,c=rule,w=1):
    g.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)


def cell(x,y,c):
    g.rounded_rectangle((2*(x-12),2*(y-13),2*(x+12),2*(y+13)),radius=5,fill=c)


comp = s["comparison"]
levels = len(s["levels"])
text(49,43,"COMPASS    /    STUDY 298      +      PICARD SPECTRUM     60.30 - 62.30",15,teal,True)
text(49,93,"Which missing primes can the wave reveal?",38,ink,True)
text(49,142,"Exploratory overlap only    /    20 shared levels out of 21 per search    /    Official score withheld",19,red,True)
line(49,179,1461,179)
for x,label in [(88,"PRIME"),(187,"NORM"),(299,"FORECAST"),(1108,"LEVELS"),(1250,"WORST ERROR"),(1399,"VERDICT")]:
    text(x,222,label,15,muted,True,"mm")
text(695,207,"MATCHED CANDIDATE IN SPECTRAL ORDER",14,muted,True,"mm")
dx = 632/(levels-1)
for j in range(levels):
    text(380+dx*j,239,str(j+1),13,muted,False,"mm")
for i,(p,row) in enumerate(zip(labels,s["cases"],strict=True)):
    y = 274+40*i
    a,b = p["target"]
    text(49,y,str(a)+" + "+(str(b) if b>1 else "")+"i",17,ink,True)
    text(187,y,str(row["norm"]),17,ink,False,"mm")
    text(299,y,"Yes" if p["yes"] else "No",17,blue if p["yes"] else muted,True,"mm")
    for j,errors in enumerate(s["errors"]["pair"]):
        e = errors[i]
        color = teal if e<1e-5 else ("#EFBB84" if e<1e-3 else "#D9E0E4")
        cell(380+dx*j,y,color)
    text(1108,y,str(row["counts"]["pair"])+" / "+str(levels),17,ink,False,"mm")
    text(1250,y,"%.2e"%row["worst"]["pair"],17,ink,False,"mm")
    ok = row["passed"]["pair"]==p["yes"]
    text(1399,y,"Correct" if ok else "Miss",17,teal if ok else red,True,"mm")
    if i<len(labels)-1 and labels[i+1]["yes"]!=p["yes"]:
        line(49,y+20,1460,y+20,blue,1)
line(49,870,1460,870)
for x,c,t in [(61,teal,"Pass"),(210,"#EFBB84","Miss below 0.001"),(469,"#D9E0E4","Miss of 0.001 or more")]:
    cell(x,907,c)
    text(x+24,907,t,16,ink)
text(1458,907,"A yes requires all "+str(levels)+" matched levels to pass.",17,ink,True,"rm")
g.rounded_rectangle((98,1896,2922,2042),radius=18,fill="#E4EFEC")
for x,k,t in [(72,"yes","Compass"),(535,"radius","Radius alone"),(966,"single","Each prime in isolation")]:
    text(x,984,t+"     "+str(comp[k]["correct"])+" / 15 correct",19,ink,True)
buf = BytesIO()
im.save(buf,format="PNG")
path = Path("REACH298.png")
if sys.argv[1:]==["--write"]:
    with path.open("xb") as f:
        f.write(buf.getvalue())
elif sys.argv[1:]!=["--check"]:
    raise ValueError("mode")
if path.read_bytes()!=buf.getvalue():
    raise ValueError("replay")
