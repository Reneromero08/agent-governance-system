"""Display all pairings and the scale measurements from the anonymous matrices.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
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
def point(x,y,r,c):
    pen.ellipse((2*x-r*2,2*y-r*2,2*x+r*2,2*y+r*2),fill=c)


from math import cos,sin,pi
def line(x,y,u,v,c,w=1):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)
def circle(x,y,r,c,w=1):
    pen.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),outline=c,width=2*w)
from math import log10
from cmath import phase
data=get("audit")
masks=["small","lift","4th","3rd"]
txt(48,43,"PRIMON      /      SPATIAL THETA WAVES    +    COMPLEX GAS                                      36 PAIRS",16,teal,True)
txt(46,97,"Sharing a wave does not identify its source",36,ink,True)
txt(49,149,"At level 99 the wave shares four directions with level 11 and the same four with 275. Its own level shares one or none.",17,slate)
rect_(44,187,762,490,white)
rect_(825,187,429,490,white)
txt(68,223,"Shared directions by instrument pair",21,ink,True)
txt(68,267,"Gas level",15,slate,True)
for i,q in enumerate([45,63,99]):
    x=190+201*i
    txt(x+93,266,"Gas family "+str(q//9),16,ink,True,"mm")
    for j,t in enumerate(["small","lift","1,2,4","1,2,3"]):
        txt(x+21+j*48,333,t,13,slate,False,"mm")
    for c in data["pairs"]:
        if c["q"]!=q:
            continue
        k=c["mask"]
        g=[5,7,11].index(c["system"])
        xx=190+g*201+k*48
        y=359+69*i
        if i==0:
            txt(xx+21,303,str(c["r"]),15,ink,True,"mm")
        rect_(xx,y,43,59,("#EBEFF1" if c["dim"]==0 else (teal if k<2 else purple)))
        txt(xx+21,y+30,str(c["dim"]),20,white if c["dim"] else "#65727F",True,"mm")
    txt(73,388+69*i,"Wave "+str(q),17,ink,True)
txt(67,594,"On the same level the gas instrument keeps two channels fixed.",16,slate)
txt(67,625,"Reading channel 4 instead of 3 creates one shared direction.",16,slate)
txt(847,222,"How the scales separate",20,ink,True)
txt(847,264,"Wave 99 paired with three gas levels",15,slate)
for i,k in enumerate([0,2,1]):
    c=next(c for c in data["pairs"] if c["dim"] and c["q"]==99 and c["mask"]==k)
    y=307+i*73
    col=teal if k!=2 else purple
    txt(847,y,"Gas "+str(c["r"]),17,ink,True)
    txt(1226,y,c["ratio"],17,col,True,"rm")
    rect_(847,y+21,378,10,gray)
    rect_(847,y+21,round(378*float(Fraction(c["ratio"]))*9/25),10,col)
line(847,522,1226,522,gray)
txt(847,557,"Gas level / wave level",18,ink,True)
txt(847,593,"Each ratio came from the coefficient",16,slate)
txt(847,622,"norms before the labels were opened.",16,slate)
rect_(44,699,1210,65,ink)
txt(67,731,"9 pairs with overlap",18,white,True)
txt(389,731,"27 empty intersections",18,white,True)
txt(786,731,"51 / 51 held-out comparisons passed",18,white,True)
txt(46,785,"Repeated directions across pairs count once per comparison. Three distinct spatial directions are insensitive to reflection.",14,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("OVERLAP.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("OVERLAP.png","wb") as f:
        f.write(out.getvalue())
