"""Joint separation and actual zeros of fixed angular combinations.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
import json,sys
from pathlib import Path
def load(name):
    return json.loads(Path(name+".json").read_text())
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from math import hypot

ink="#102C41"
slate="#456173"
teal="#086A6F"
purple="#6550B4"
orange="#B34E23"
bg="#F8F8F4"
white="#FFFFFF"
gray="#CBD6D9"
image=Image.new("RGB",(2820,1740),bg)
pen=ImageDraw.Draw(image)
def txt(x,y,t,size=16,col=ink,bold=False,anchor="lm"):
    f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size*2)
    pen.text((x*2,y*2),t,fill=col,font=f,anchor=anchor)
def rect_(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def axis(x,y,u,v,c=gray):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2)


from math import exp,pi,sqrt
def dot(x,y,r,c):
    pen.ellipse((2*x-2*r,2*y-2*r,2*x+2*r,2*y+2*r),fill=c)

import math


def line(x,y,u,v,c,w=3):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)

from flint import arb
turn=float(arb(load("switch")["threshold"]).mid())
txt(50,43,"PRIMON     /     PICARD WAVES                                        LOG CONTRASTS     \u2022     ANGULAR ORDERS 4 AND 8",16,teal,True)
txt(48,103,"Every fixed mix can vanish. The pair never does.",42,ink,True)
txt(51,155,"Third occupied window    /    r \u2248 64.6422484           \u2022           w = \u03c3 + iT           \u2022           \u03c3 \u2265 4.5",22,slate)
rect_(45,193,633,500,white)
rect_(696,193,667,500,white)
txt(70,228,"Where one fixed contrast vanishes",23,ink,True)
txt(70,266,"Each mark encloses one zero of the indicated contrast.",17,slate)
X=lambda a:135+118*(a-7.5)
Y=lambda a:583-5.5*a
for a in [0,10,20,30,40,50]:
    axis(X(7.5),Y(a),X(11.7),Y(a))
    txt(116,Y(a),str(a),15,slate,False,"rm")
txt(68,306,"T",17,ink,True)
for a in [8,9,10,11]:
    axis(X(a),Y(0),X(a),Y(50))
    txt(X(a),603,str(a),15,slate,False,"mm")
txt(634,603,"\u03c3",18,ink,True)
def mark(x,y,k):
    if k=="4":
        dot(x,y,7,teal)
    elif k=="8":
        rect_(x-6,y-6,12,12,purple)
    else:
        pen.polygon([(2*x,2*y-16),(2*x+16,2*y),(2*x,2*y+16),(2*x-16,2*y)],fill=orange)
for row in load("disks"):
    if row["passed"]:
        a,b=map(float,row["center"])
        mark(X(a),Y(b),row["name"])
for i,(k,title) in enumerate([("4","Order 4"),("8","Order 8"),("complex","Order 4 + i \u00d7 order 8")]):
    x=94+146*i
    mark(x,638,k)
    txt(x+16,638,title,16,ink,True)
txt(71,673,"Radius 0.02. Symbols enlarged. Five attempts unresolved.",16,slate)
txt(722,228,"A binary choice avoids every zero",24,ink,True)
txt(722,266,"Lower bounds on 1,000 \u00d7 5^(\u03c3/2) \u00d7 |chosen contrast|",17,slate)
X=lambda a:771+532*(a-9)/.5
Y=lambda a:582-61*a
for a in [0,1,2,3]:
    axis(X(9),Y(a),X(9.5),Y(a))
    txt(756,Y(a),str(a),15,slate,False,"rm")
for a in [9,9.1,9.2,9.3,9.4,9.5]:
    axis(X(a),Y(0),X(a),Y(3.5))
    txt(X(a),603,str(a),15,slate,False,"mm")
txt(1336,603,"\u03c3",18,ink,True)
for k in range(24):
    x=X(9)+k*22
    line(x,Y(1),x+10,Y(1),slate,1)
line(X(turn),Y(0),X(turn),Y(3.5),ink,1)
txt(X(turn),307,"Switch at 9.17453",16,ink,True,"mm")
for j in range(500):
    a=9+j/1000
    b=a+.001
    for col,f,on in [(teal,lambda x:39.8*x-35.6,a<turn),(purple,lambda x:15.35-15.55*x,a>=turn)]:
        u,v=[f((5/13)**((z-9)/2)) for z in (a,b)]
        if on or (u>0 and v>0):
            line(X(a),Y(u),X(b),Y(v),col if on else gray,4 if on else 2)
dot(X(turn),Y(1.03),6,ink)
txt(742,641,"Cancel 17 mode",17,teal,True)
txt(963,641,"Cancel 13 mode",17,purple,True)
txt(1173,641,"Floor = 1",17,slate,True)
txt(722,673,"The chosen bound stays above 1 across the half-plane.",16,slate)
rect_(45,717,1318,117,ink)
for i,(key,value) in enumerate([("CERTIFIED EXAMPLES","11 disks checked twice"),("SWITCH TRANSFER","4 of 4 occupied windows"),("INSTRUMENT COST","2 inputs, 1 complex output")]):
    x=72+426*i
    txt(x,753,key,15,"#9BE3D6",True)
    txt(x,796,value,22,white,True)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    if Path("JOINT.png").read_bytes()!=out.getvalue():
        raise ValueError("chart")
else:
    with open("JOINT.png","xb") as f:
        f.write(out.getvalue())
