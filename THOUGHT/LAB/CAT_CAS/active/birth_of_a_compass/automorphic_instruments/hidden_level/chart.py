"""Show the inferred phase modulation and the ambiguity after depletion.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish the scale of the masked gas from the level of its source
OFF-FRAME: prime conductor, good prime deletion, bounded oldspace and holomorphic completion grammar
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
import math,cmath
data=get("prediction")
key=get("key")
txt(45,40,"PRIMON    /    HIDDEN LEVEL                                        COMPLEX PHASE    +    SPATIAL INTERVENTION",14,teal,True)
txt(43,102,"The gas reveals the missing prime and hides the source",36,ink,True)
txt(45,154,"Four primitive forms, three deletions each. Within each row, every source gives the same depleted function.",18,slate)
rect_(43,194,627,480,white)
rect_(688,194,567,480,white)
txt(67,233,"What the gas retains",22,ink,True)
txt(67,273,"Phase velocity after removing conductor drift",16,slate)
txt(67,302,"N = 37     /     p = 2     /     theoretical curves",15,slate)
for v in [-1,0,1,2,3,4,5,6,7]:
    if v in (-1,0,2,4,6):
        y=547-32*v
        axis(113,y,628,y)
        txt(94,y,str(v),13,slate,False,"rm")
for a,color in [(-2,purple),(0,teal)]:
    pts=[]
    for j in range(601):
        t=2*math.pi*j/600
        z=cmath.exp(-1j*t)/2
        speed=2*math.log(2)*(z*(a-4*z)/(1-a*z+2*z*z)).real
        pts.append((2*(113+515*j/600),2*(547-32*speed)))
    pen.line(pts,fill=color,width=6)
for j in range(5):
    txt(113+515*j/4,605,["0","\u03c0/2","\u03c0","3\u03c0/2","2\u03c0"][j],14,slate,False,"mm")
txt(73,647,"37.a   trace -2",15,purple,True)
txt(246,647,"37.b   trace 0",15,teal,True)
txt(625,647,"angle = t log 2",15,slate,False,"rm")
txt(713,233,"What two spatial readings recover",22,ink,True)
txt(713,272,"Source levels per packet",16,slate)
for x,t in [(731,"Form"),(813,"p"),(892,"N"),(977,"Np"),(1092,"Np\u00b2")]:
    txt(x,311,t,14,slate,True)
for i in range(4):
    for j,p in enumerate([2,3,5]):
        L=[d for d,k in zip(data,key) if k[:2]==[i,p]]
        n=L[0]["N"]
        y=341+(i*3+j)*25
        txt(731,y,["37.a","37.b","43.a","53.a"][i],14,ink,not j)
        txt(813,y,str(p),14)
        for h,x in enumerate([889,966,1068]):
            for k in range(sum(d["level"]==n*p**h for d in L)):
                rect_(x+k*34,y-8,30,16,[teal,purple,orange][h])
txt(731,652,"One block per distinct wave",14,slate)
rect_(43,692,1212,65,ink)
txt(67,724,"12 distinct gas packets",20,white,True)
txt(386,724,"81 / 81 sources resolved",20,white,True)
txt(770,724,"162 / 162 complex predictions agreed",20,white,True)
txt(45,782,"Corrected source. The fixed pair tied the adaptive selector. The inference assumes good-prime deletion and a bounded family of dilations.",14,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("LEVEL.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("LEVEL.png","wb") as f:
        f.write(out.getvalue())
