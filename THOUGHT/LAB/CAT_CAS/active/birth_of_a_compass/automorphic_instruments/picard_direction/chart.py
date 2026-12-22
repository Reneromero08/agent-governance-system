"""Acquisition losses, identity and precision.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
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
txt(46,41,"PRIMON     /     PICARD CRITICAL LINE                                     SEVEN OCCUPIED WINDOWS",16,teal,True)
txt(44,94,"Three exact directions suffice. Eighteen can fail.",34,ink,True)
txt(47,144,"Numbers give usable directions out of 18. Color shows what the blinded reader recovered from their intervals.",17,slate)
rect_(42,180,731,485,white)
rect_(788,180,470,485,white)
txt(61,213,"Deleted prime",16,ink,True)
txt(225,213,"Window ID",16,slate)
for i in range(7):
    txt(247+75*i,249,str(i),16,ink,True,"mm")
for k,name in enumerate(["1 + i","2 + i","1 + 2i","3","3 + 2i","2 + 3i","4 + i","1 + 4i"]):
    y=294+k*47
    txt(80,y,name,18,ink,True)
    for (j,i,n,g,kept,pos,wd,cd,test) in data["rows"][7*k:7*k+7]:
        x=247+75*i
        color=teal if kept==1 and wd<6*10**14 else (purple if kept==1 else "#E8EDF0")
        rect_(x-35,y-20,70,40,color)
        txt(x,y,str(n),16,white if kept==1 else ink,True,"mm")
txt(813,217,"Where information was lost",21,ink,True)
def bar(y,lab,n,total,col):
    txt(816,y,lab,16,ink)
    txt(1232,y,f"{n} / {total}",16,col,True,"rm")
    rect_(816,y+20,416,13,gray)
    rect_(816,y+20,416*n/total,13,col)
s=data["scores"]
bar(271,"Nonzero in full reference",s["reference"],1008,ink)
bar(347,"Usable after deletion",s["usable"],1008,slate)
bar(423,"Prime identified",s["paired"],56,purple)
bar(499,"Prime and trace within 0.03",s["paired_narrow"],56,teal)
line(815,562,1232,562,gray)
txt(815,589,"With the deletion label supplied, calibration",16,slate)
txt(815,618,"alone met the trace target in all 56 cases.",16,slate)
for x,c,t in [(53,teal,"Prime and trace"),(354,purple,"Prime only"),(612,"#E8EDF0","Identity unresolved")]:
    rect_(x,695,24,24,c)
    txt(x+37,708,t,17,ink,True)
txt(47,767,"Exact result for a fixed grid and real trace model. Every pair of times admits a collision. The first three positive times suffice.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("DIRECTIONS.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("DIRECTIONS.png","wb") as f:
        f.write(out.getvalue())
