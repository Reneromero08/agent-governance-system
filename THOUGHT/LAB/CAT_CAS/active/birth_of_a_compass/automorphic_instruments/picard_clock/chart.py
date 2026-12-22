"""An angular area certificate and an independent ceiling.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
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


from audit import candidate
a=get("phase")
p=a["matches"][0]
grade=get("grade")
orders=get("orders")
def center(v):
    return sum(v)/(2*Z)
def xy(z):
    return (283+240*center(z[0]),418-240*center(z[1]))
def line(A,B,c,width=2):
    pen.line([tuple(2*u for u in pt) for pt in (A,B)],fill=c,width=2*width)
txt(50,40,"PRIMON     /     INDEPENDENT CALIBRATION                               FOURTH PICARD WINDOW",16,teal,True)
txt(48,99,"A conserved area reveals the step between readings",36,ink,True)
txt(50,151,"Angular data fix the phase. One continued value rules out arbitrarily many extra turns.",21,slate)
txt(50,217,"1   Three observations at norm 5",22,ink,True)
txt(666,217,"2   Which absolute order fits?",22,ink,True)
O=(283,418)
A,B,C=list(map(xy,a["points"]))
for b,d,col in [(A,B,"#C2E4DE"),(B,C,"#DCD5F4")]:
    pen.polygon([tuple(2*x for x in pt) for pt in (O,b,d)],fill=col)
line((53,418),(595,418),gray,1)
line((283,245),(283,586),gray,1)
for v in [A,B,C]:
    line(O,v,slate,1)
line(A,B,teal,3)
line(B,C,purple,3)
for i,(v,z) in enumerate(zip([A,B,C],["A","B","C"])):
    point(*v,7,ink)
    txt(v[0]+13,v[1]-13,z,18,ink,True)
for j,z in enumerate(p["next"]):
    end=xy(z)
    yes=grade["grades"][0]["continuation"][0][j]
    col=orange if yes else slate
    point(*end,7,col)
    txt(end[0]+12,end[1]+(-20 if yes else 21),"Held-out match" if yes else "Other direction",15,col,True)
txt(232,259,"Im",15,slate)
txt(578,440,"Re",15,slate)
txt(427,459,"0.299",14,teal,True,"mm")
txt(404,364,"0.299",14,purple,True,"mm")
txt(50,611,"The two shaded triangles have equal area.",17,ink,True)
txt(50,642,"The choice of middle point survives all six permutations.",15,slate)
x=lambda n:720+5.76*n
y=lambda t:417-74*t
cut=orders["first_excluded_and_up"]
rect_(x(cut),258,58,320,"#F5E1D7")
for k in range(-2,3):
    line((720,y(k)),(1262,y(k)),gray,1)
    txt(696,y(k),str(k),14,slate,False,"rm")
for k in range(0,93,4):
    point(x(k),y(float(candidate(k))),6 if k in orders["compatible"] else 4,
          orange if k>=cut else teal if k in orders["compatible"] else slate)
    if k%16==0 or k==cut:
        txt(x(k),586 if k!=cut else 565,str(k),14,slate if k!=cut else orange,True,"mm")
t=center(p["trace"])
line((720,y(t)),(1261,y(t)),teal,1)
txt(x(16)+14,y(t)-18,"16",18,teal,True)
txt(666,611,"Only order 16 matches the measured trace below 84.",17,ink,True)
txt(666,642,"The red strip begins where the value at s = -5 excludes all orders.",15,slate)
rect_(47,686,1205,77,ink)
txt(71,725,"9/9",28,white,True)
txt(155,725,"triple-order responses predicted",18,white)
txt(549,725,"0/9",28,white,True)
txt(628,725,"doubled controls accepted",18,white)
txt(973,725,"4+",28,white,True)
txt(1036,725,"components on A",18,white)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("CLOCK.png").read_bytes()==out.getvalue(),"image drift")
else:
    with open("CLOCK.png","xb") as f:
        f.write(out.getvalue())
