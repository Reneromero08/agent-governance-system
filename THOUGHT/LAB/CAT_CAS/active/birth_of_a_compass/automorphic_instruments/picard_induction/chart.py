"""Separate spatial reconstruction, branch averaging and accuracy.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the prime square without a local recurrence in the spatial reconstruction
OFF-FRAME: inherited occupied Picard windows, growth, parity and full level inversion
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *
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
image=Image.new("RGB",(2600,1610),bg)
pen=ImageDraw.Draw(image)
def txt(x,y,t,size=16,col=ink,bold=False,anchor="lm"):
    f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size*2)
    pen.text((x*2,y*2),t,fill=col,font=f,anchor=anchor)
def rect_(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def axis(x,y,u,v,c=gray):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2)
data=get("validation")
txt(45,42,"PRIMON    /    PICARD WAVES                                     SPATIAL INVERSION     +     LOCAL ARITHMETIC",14,teal,True)
txt(44,100,"Averaging two waves changes the prime-square law",38,ink,True)
txt(45,155,"Each prime and all its multiples were hidden. The first and second powers were reconstructed separately.",19,slate)
rect_(43,195,723,486,white)
rect_(784,195,472,486,white)
txt(68,230,"Excess over the scalar prediction",23,ink,True)
txt(68,268,"Even component only, by prime norm and spectral window",16,slate)
X=lambda x:173+x*236
for i in [0,.5,1,1.5,2]:
    axis(X(i),307,X(i),611)
    txt(X(i),633,str(i),14,slate,False,"mm")
for j,n in enumerate([2,5,9,13,17]):
    y=336+j*61
    txt(79,y,"N = "+str(n),16,ink,True)
    group=[r for r in data if sum(x*x for x in r["p"])==n and r["p"][0]>=r["p"][1]]
    for k,r in enumerate(group):
        a,b=[X(x/Z) for x in r["even"]]
        rect_(a-1.5,y-20+11*k,max(3,b-a+3),7,orange if r["even_rejected"] else teal)
txt(69,660,"Four windows per row, in order. Each bar spans the error interval.",14,slate)
txt(808,230,"With both components",23,ink,True)
txt(808,270,"Error in the predicted square",16,slate)
for k,i in enumerate(range(3,7)):
    txt(837,340+k*55,str(i+1),17,ink,True)
    group=[r for r in data if r["center"]==i]
    for j,r in enumerate(group):
        x=888+42*j
        if not k: txt(x,303,str(sum(v*v for v in r["p"])),14,slate,True,"mm")
        rect_(x-17,322+k*55,34,36,teal if r["sharp"] else purple)
        txt(x,340+k*55,"+" if r["sharp"] else "~",20,white,True,"mm")
txt(810,555,"24 within 0.03",17,teal,True)
txt(810,586,"8 compatible but wider",17,purple,True)
txt(810,626,"Split primes have two orientations.",15,slate)
txt(810,653,"Window numbers refer to occupied centers.",14,slate)
rect_(43,698,1213,64,ink)
txt(66,730,"Scalar law     c(p\u00b2) = c(p)\u00b2 \u2212 1",21,white,True)
txt(504,730,"The excess is the squared half-difference between branches.",18,white)
txt(46,785,"Seven known spectral windows. Three selected the law from 343 integer quadratics. Four tested it. Interval agreement is a consistency check.",14,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("SQUARE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("SQUARE.png","wb") as f:
        f.write(out.getvalue())
