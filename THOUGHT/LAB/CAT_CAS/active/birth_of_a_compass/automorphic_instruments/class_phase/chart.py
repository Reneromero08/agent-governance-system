"""Class phases and the exact scale alias.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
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
txt(46,41,"PRIMON     /     WEIGHT-ONE THETA WAVES                                     CRITICAL-LINE PHASE",16,teal,True)
txt(44,93,"When a missing prime reveals the wave",36,ink,True)
txt(47,143,"Nine directions identify 53 of 54 deleted factors uniquely. For 30 of 60 records, the same mask can never resolve identity.",16,slate)
rect_(42,184,708,475,white)
rect_(766,184,491,475,white)
txt(62,216,"How many characters remain possible?",20,ink,True)
txt(62,254,"Scale",14,slate)
txt(157,254,"Prime removed from the gas",14,slate)
cols=[1,2,3,5,7,11,13,17,19,23]
for j,p in enumerate(cols):
    txt(180+56*j,292,"none" if p==1 else str(p),14,slate,True,"mm")
for t,d in enumerate([23,47,71]):
    y=342+t*75
    txt(87,y,str(d),20,ink,True,"mm")
    for j,p in enumerate(cols):
        x=180+56*j
        vals={n for e,l,q,k,s,n,r in data["rows"] if d==e and p==q}
        n,=vals
        rect_(x-25,y-28,50,56,[None,teal,purple,orange][n])
        txt(x,y,str(n),19,white,True,"mm")
txt(62,563,"After allowing the class model. The unmasked direction",16,slate)
txt(62,590,"cannot distinguish characters of the same scale. One new",16,slate)
txt(62,617,"prime separated every tie at a single frequency.",16,slate)
txt(788,216,"A false scale fits exactly",20,ink,True)
txt(788,254,"Scale 23 without deletion. Dots 1 and 9 nearly coincide.",14,slate)
from math import log
def node(t):
    return (1010+139*cos(t),438-139*sin(t))
circle(1010,438,139,gray,2)
line(838,438,1182,438,gray)
line(1010,281,1010,595,gray)
measured=next(v for (d,l,p),v in zip(get("key"),get("phases")) if d==23 and p==1)
for j,(a,b) in enumerate(measured,1):
    x=1010+139*a/1e18
    y=438-139*b/1e18
    # Scale one, extra polynomial 1+z
    z=complex(cos(-j*log(23)/4),sin(-j*log(23)/4))
    w=(1+z)/(1+z.conjugate())
    u,v=node(phase(w))
    need(hypot(x-u,y-v)<1e-8,"alias")
    circle(u,v,10,orange,2)
    point(x,y,5,teal)
txt(790,609,"Filled dots show the nine observed directions.",15,teal,True)
txt(790,634,"Rings use scale 1 and an extra factor 1 + z.",15,orange,True)
rect_(42,688,1215,65,ink)
txt(66,720,"6 underlying waves",18,white,True)
txt(395,720,"12 complex forecasts passed",18,white,True)
txt(828,720,"16 wrong forecasts rejected",18,white,True)
txt(45,781,"The 60 masks reuse six waves. Given that roster, one fixed phase at prime 2 already separates them. No adaptive speedup.",14,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("PHASES.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("PHASES.png","xb") as f:
        f.write(out.getvalue())
