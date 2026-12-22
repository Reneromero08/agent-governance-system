"""Display the measured conjugate pairs, indexed by norm.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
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
txt(48,40,"PRIMON       /       ARITHMETIC FROM SPATIAL REFLECTION                              PICARD WINDOW  06",16,teal,True)
txt(46,93,"A missing prime leaves a direction in the wave",37,ink,True)
txt(48,148,"Two coarse height measurements give the norm. A signed fourth harmonic separates the six mirrored pairs.",19,slate)
rect_(44,188,587,478,white)
rect_(652,188,604,478,white)
txt(65,221,"1    Gaussian primes, one per unit orbit",21,ink,True)
txt(672,221,"2    Phase measured on two circles",21,ink,True)
colors={17:"#007A75",41:"#594DB0",73:"#B43D48",89:"#1978B4",97:"#A75E09",113:"#B33386",9:slate,49:slate}
def axis(v):return 167+34*v
for v in range(11):
    line(axis(v),259,axis(v),599,gray)
    line(167,599-34*v,507,599-34*v,gray)
    if v%2==0:
        txt(axis(v),616,str(v),13,slate,anchor="mm")
        txt(149,599-34*v,str(v),13,slate,anchor="rm")
line(167,599,507,259,slate)
txt(518,602,"Re",14,slate)
txt(119,262,"Im",14,slate,anchor="rm")
txt(337,644,"Labels show the norm  a\u00b2 + b\u00b2",15,slate,anchor="mm")
x0,y0,rad=940,431,164
line(x0-207,y0,x0+210,y0,gray)
line(x0,y0-rad-14,x0,y0+rad+14,gray)
circle(x0,y0,rad,ink,2)
txt(x0,418,"B / conjugate(A)",16,ink,True,"mm")
txt(x0,448,"angle = \u22128 arg(\u03bb)",16,slate,False,"mm")
txt(x0,644,"The two real primes coincide at +1.",15,slate,False,"mm")
labels=get("secret")
rows=get("angular")["rows"]
for (a,b),v in zip(labels,rows):
    n=v["n"]
    c=colors[n]
    x,y=axis(a),599-34*b
    point(x,y,8,white)
    point(x,y,6,c)
    txt(x+10,y-9,str(n),14,c,True)
    if n==49:
        continue
    u,t=[sum(z)/(2*Z) for z in v["measured"]]
    x,y=x0+rad*u,y0-rad*t
    point(x,y,9,white)
    point(x,y,7,c)
    anchor="lm" if u>0 else "rm"
    shift={73:10,97:-5,17:-6,89:14}.get(n,0)
    txt(x+12*(1 if u>0 else -1),y-5*t-shift*(1 if t>0 else -1),str(n) if n!=9 else "9, 49",15,c,True,anchor)
rect_(44,687,1212,77,ink)
for x,big,label in [(67,"8","distinct height pairs"),(420,"14 / 14","prime labels recovered"),(865,"14 / 14","gas values matched")]:
    txt(x,725,big,25,white,True)
    txt(x+(43 if x<100 else 120),725,label,17,white)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("PHASE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("PHASE.png","wb") as f:
        f.write(out.getvalue())
