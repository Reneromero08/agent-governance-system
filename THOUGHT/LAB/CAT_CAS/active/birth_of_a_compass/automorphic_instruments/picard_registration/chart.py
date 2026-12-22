"""Map angular responses and identify the false acceptances.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection geometry from unpaired field values and transfer to new arithmetic
OFF-FRAME: Gaussian parent, unit-invariant quadratic twists, calibrated coordinates and spatial values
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
data=get("score")
fits=get("fit")
ins=get("invariant")
txt(48,42,"PRIMON       /       TWO UNPAIRED WAVE PATCHES                                               PICARD WINDOW  07",16,teal,True)
txt(46,97,"Four waves share a scale. Their angles give them away.",36,ink,True)
txt(48,152,"At norm 697, every twist removes one prime over 17 and one over 41. The fourth harmonic tells us which pair.",18,slate)
rect_(43,195,566,473,white)
rect_(631,195,624,473,white)
txt(67,234,"One scale, four measured phases",21,ink,True)
txt(67,269,"Angle around the ring = four times the offset",16,slate)
xc,yc,rad=320,458,138
line(xc-rad-12,yc,xc+rad+12,yc,gray)
line(xc,yc-rad-12,xc,yc+rad+12,gray)
circle(xc,yc,rad,gray,2)
for i,r in enumerate(data):
    if r["n"]!=697:
        continue
    t=4*fits[i]["offset"][1]
    x,y=xc+rad*cos(t),yc-rad*sin(t)
    col=teal if sin(t)>0 else purple
    line(xc,yc,x,y,col,2)
    point(x,y,8,col)
    a,b=ins[i]["options"][0]
    txt(x+(16 if x>xc else -16),y,f"{a} + {b}i",16,col,True,"lm" if x>xc else "rm")
point(xc,yc,4,ink)
txt(67,638,"Each label generates a different missing ideal product.",15,slate)
txt(655,234,"Would the wrong mirror still pass?",21,ink,True)
txt(655,269,"Largest wave error as a fraction of peak, log scale",16,slate)
xp=lambda v:742+(log10(v)+3)*149
for v,n in zip([.001,.01,.1,1],["0.1%","1%","10%","100%"]):
    x=xp(v)
    line(x,310,x,586,ink if v==.01 else gray)
    txt(x,301,n,14,ink,v==.01,"mm")
txt(659,301,"Norm",14,slate)
for j,r in enumerate(sorted(data,key=lambda r:r["other"])):
    y=323+j*23
    col=orange if r["wrong_pass"] else teal
    txt(658,y,str(r["n"]),15,ink)
    rect_(742,y-5,xp(r["other"])-742,10,col)
for x,col,t in [(656,orange,"8 false passes"),(907,teal,"4 rejected")]:
    point(x+6,632,6,col)
    txt(x+21,632,t,16,col,True)
rect_(43,686,1212,72,ink)
txt(67,722,"12/12  gas forecasts match",18,white,True)
txt(446,722,"10/12  signed phase checks resolve",18,white,True)
txt(915,722,"2  unresolved at norm 657",18,white,True)
txt(46,783,"One Picard parent. Gas and spatial estimates share its coefficients. Signed phase check added after scoring, conditional on scale.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("ANGLES.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("ANGLES.png","wb") as f:
        f.write(out.getvalue())
