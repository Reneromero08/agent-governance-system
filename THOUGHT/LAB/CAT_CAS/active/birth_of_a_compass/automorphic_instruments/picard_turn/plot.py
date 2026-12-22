"""Render the split between common radial phase and arithmetic phase.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from shared import *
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

from math import atan,degrees
data=load("grade")["rows"]
score=load("cross")["rows"]
proof=load("collision")["orders"]
picks=load("read")["orders"]
def line(x,y,u,v,c,w=3):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)
txt(54,46,"PRIMON     /     PICARD WAVES                                       01     COMMON RESPONSE         02     ARITHMETIC CONTRAST",16,teal,True)
txt(51,106,"What survives when the common rotation cancels?",39,ink,True)
txt(53,153,"Four certified spectral windows    \u2022    Two angular orders    \u2022    Length variable w = 4.5 + iT",20,slate)
rect_(46,198,634,505,white)
rect_(697,198,667,505,white)
txt(70,236,"01   The radial kernel turns by 45\u00b0",24,ink,True)
txt(70,274,"Phase relative to the frozen gamma interpolator",17,slate)
X=lambda d:365+d*246
Y=lambda a:558-a*2.52
for a in [0,45,90]:
    axis(105,Y(a),635,Y(a))
    txt(98,Y(a),str(a)+"\u00b0",15,slate,False,"rm")
for d in [-1,-.5,0,.5,1]:
    axis(X(d),Y(90),X(d),Y(0))
    txt(X(d),582,str(d),15,slate,False,"mm")
for j in range(-200,200):
    f=lambda t:degrees(atan(exp(pi*t)))
    line(X(j/200),Y(f(j/200)),X((j+1)/200),Y(f((j+1)/200)),ink,2)
for a in data:
    if a["i"]<2:continue
    color=teal if a["h"]==4 else purple
    x=X((a["i"]-4)/2)+(6 if a["h"]==8 else -6)
    if not a["no_zero"]:
        txt(x,305,"?",19,color,True,"mm")
        continue
    l,u=[Y(float(R(e).mid())) for e in a["phase"]]
    line(x,l,x,u,color,3)
    for y in [l,u]:
        line(x-5,y,x+5,y,color,2)
txt(366,613,"Height T minus the spectral center r",16,slate,False,"mm")
txt(68,652,"Spatial bounds",16,ink,True)
txt(216,652,"Order 4",16,teal,True)
txt(308,652,"Order 8",16,purple,True)
txt(405,652,"?   Phase unresolved",16,slate)
txt(69,682,"The radial prediction alone traces the dark curve.",16,slate)
txt(723,236,"02   One prime can set the mean rate",23,ink,True)
txt(723,274,"Log of the gas ratio at opposite angular orientations",17,slate)
for x,s in [(725,"Center r"),(915,"Order 4"),(1118,"Order 8")]:
    txt(x,320,s,17,slate,True)
for i in range(4):
    y=366+53*i
    txt(726,y,score[2*i]["center"][:9],19,ink,True)
    for j in range(2):
        a=score[2*i+j]
        color,label=(teal,"Clockwise") if a["clockwise"] else ((purple,"Separated") if a["separated"] else (orange,"Collisions"))
        if label=="Collisions":
            need(i==2 and proof[str(a["h"])]["crossing"],"sign proof")
        x=913+204*j
        rect_(x,y-19,184,39,color if label!="Open" else "#E9EEF0")
        txt(x+92,y,label,18,white if label!="Open" else slate,True,"mm")
txt(725,581,"Clockwise     Strict one-way rotation, every height.",17,teal,True)
txt(725,616,"Separated    The two orientations can never agree.",17,purple,True)
txt(725,651,"Collisions      Infinitely many exact ties in the strip.",17,orange,True)
txt(725,683,"Domain  Re w \u2265 4.5     /     Strip  4.5 < Re w < 24",16,slate)
rect_(46,727,1318,108,ink)
txt(71,758,"NORM CANDIDATES   /   FIRST WINDOW",15,"#9BE3D6",True)
txt(71,797,"Integer search from 2 to 484",20,white,True)
for i,(name,label) in enumerate([("low","Low pair"),("high","Five high points"),("whole","Together")]):
    x=539+262*i
    a,b=[picks[k][name] for k in ("4","8")]
    txt(x,758,label,17,"#9BE3D6",True)
    txt(x,797,(str(len(a))+"  /  "+str(len(b))+" left") if name!="whole" else ("Only "+str(a[0])+" in both"),21,white,True)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("TURN.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("TURN.png","xb") as f:
        f.write(out.getvalue())
