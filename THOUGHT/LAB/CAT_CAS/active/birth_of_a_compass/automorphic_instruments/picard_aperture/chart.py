"""Where a third component defeats a prime check.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains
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
tm={(i,h):(sum(y)/2e24,sum(z)/2e24) for i,h,x,y,z in get("templates")}
txt(48,43,"PRIMON      /      PICARD WAVES      +      GAUSSIAN PRIME GAS",16,teal,True)
txt(46,98,"Three readings can identify the wrong wave",36,ink,True)
txt(49,150,"Each dot is a two-wave mixture that exactly matches a third window on the first three normalized readings.",17,slate)
rect_(43,196,588,455,white)
rect_(648,196,606,455,white)
txt(68,228,"The prime check can miss a third branch",19,ink,True)
txt(68,261,"Signed mismatch in the norm-two coefficient",15,slate)
txt(672,228,"The fourth reading gives a one-sided test",19,ink,True)
txt(672,261,"Shortfall below the allowed curvature, log scale",15,slate)
def xx(b,side,h):
    return 161+97*(b-1)+607*side+(h-8)*1.5
def y1(x):
    return 455-95*x
def y2(x):
    return 572-84*(log10(x)+9)
for side,vals,fn in [(0,[-1,0,1],y1),(1,[1e-9,1e-8,1e-7,1e-6],y2)]:
    left=114+607*side
    for v in vals:
        y=fn(v)
        txt(left-7,y,str(v) if not side else "1e"+str(round(log10(v))),13,slate,False,"rm")
        line(left,y,left+482,y,ink if v==0 else gray,2 if v==0 else 1)
    for b in range(1,6):
        txt(xx(b,side,8),594,str(b),15,ink,True,"mm")
    txt(left+242,628,"Imitated window   /   zero-based ID",14,slate,False,"mm")
for (row,ret) in zip(get("key"),get("returns")):
    (i,b,j,h),t=row
    if i==j:
        continue
    x=ret[1]/1e24-tm[b,h][1]
    point(xx(b,0,h),y1(x),3.1,orange if x<0 else purple)
for i,b,j,h,first,short,*_ in data["table"]:
    point(xx(b,1,h),y2(short/1e24),3.1,teal)
txt(49,677,"Five offsets per ID show the harmonics. At ID 3, opposite prime errors can cancel. The radial shortfall survives.",16,slate)
rect_(44,699,1210,65,ink)
txt(67,731,"35 pure cases retained",18,white,True)
txt(395,731,"175 imitations accepted initially",18,white,True)
txt(845,731,"175 rejected by each check",18,white,True)
txt(46,785,"Seven occupied windows, fixed common harmonic per mixture, positive weights. The test cannot exclude arbitrarily faint additions.",14,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("APERTURE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("APERTURE.png","wb") as f:
        f.write(out.getvalue())
