"""Plot the matched channels and two period roots using the saved fits.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from learn import *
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

records=load("fit")
stats=load("audit")["counts"]
sigs=load("signatures")
colors={1:orange,3:teal}
txt(48,42,"PRIMON     /     ANONYMOUS COMPLEX VALUES                                      FUNCTIONAL EQUATIONS",16,teal,True)
txt(46,99,"A shift can erase exactly what the reflection needs",37,ink,True)
txt(48,151,"The reader had to match two shuffled sets of functions. Two of the matches share a shift law but have opposite parity.",18,slate)
rect_(44,192,567,521,white)
rect_(631,192,733,521,white)
txt(69,229,"11 partners found, 2 controls rejected",21,ink,True)
txt(69,268,"First bank",16,slate)
txt(460,268,"Reflected bank",16,slate)
def yy(i):
    return 302+i*30
for i,r in enumerate(records):
    txt(78,yy(i),str(i),15,slate,True)
    txt(556,yy(i),str(i),15,slate,True)
    dot(122,yy(i),5,gray)
    dot(532,yy(i),5,gray)
for i,r in sorted(enumerate(records),key=lambda x:x[0] in [1,3]):
    if r["selected"] is None:
        txt(141,yy(i),"abstain",14,slate)
        continue
    j=r["options"][r["selected"]]["j"]
    col=(orange if i==1 else teal) if i in [1,3] else "#95A5B1"
    pts=[]
    for n in range(81):
        t=n/80
        u=t*t*(3-2*t)
        pts.append((244+820*t,2*(yy(i)+(yy(j)-yy(i))*u)))
    pen.line(pts,fill=col,width=7 if i in [1,3] else 3)
    dot(122,yy(i),6,col)
    dot(532,yy(j),6,col)
txt(657,229,"The highlighted pair",21,ink,True)
txt(657,272,"Both have conductor 11 and an imaginary shift of +1/3.",17,slate)
txt(657,330,"Roots of the step-two polynomial",18,ink,True)
txt(657,374,"Both",16,slate)
axis(808,374,1321,374)
for i in [1,3]:
    law=records[i]["options"][0]["model"]
    for z in law["roots"]:
        x=1244+303*float(dec(z).real)
        dot(x,374,10 if i==1 else 6,colors[i])
        if i==1:
            txt(x,405,"-1 - i/3" if x<1100 else "-i/3",16,slate,False,"mm")
txt(657,466,"Root of the periodic factor",18,ink,True)
txt(657,504,"w = exp(-i pi s)",15,slate)
axis(832,550,1320,550)
axis(1076,537,1076,563)
txt(1076,580,"0",15,slate,False,"mm")
for i in [1,3]:
    terms={-j:dec(z) for j,z in records[i]["options"][0]["model"]["terms"]}
    point=float((-terms[0]/terms[1]).real)
    x=1076+530*point
    dot(x,550,8,colors[i])
    txt(x,517,"Odd   /   1" if i==1 else "Even   /   3",16,colors[i],True,"mm")
    txt(x,581,format(point,"+.5f"),17,colors[i],True,"mm")
txt(657,636,"The sign is lost in a two-unit ratio.",18,ink,True)
txt(657,670,"Samples between shifts recover it.",17,slate)
rect_(45,735,1320,69,ink)
txt(69,769,"Withheld values",19,white,True)
txt(397,769,"Constant remainder     0 / 44",19,white,True)
txt(858,769,"Learned periodic factor     "+str(stats["values"])+" / 44",19,white,True)
txt(47,838,"Each point on the right represents an inferred polynomial root. Bank numbers are anonymous. The two controls have no accepted match.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("PHASE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("PHASE.png","xb") as f:
        f.write(out.getvalue())
