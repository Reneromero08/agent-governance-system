"""Display the invariant and the unsuccessful local control.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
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


from infer import ratio
from math import pi
def line(x,y,u,v,c,w=1):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)
txt(48,40,"PRIMON      /      GLOBAL COMPATIBILITY                                         PICARD WINDOWS  04  +  05",16,teal,True)
txt(46,94,"Two different spectra share one phase slope",38,ink,True)
txt(48,147,"Q(s) compares the spatial Mellin transform to the prime gas across a shift of two. Here s = x + it.",21,slate)
rect_(44,191,590,470,white)
rect_(656,191,599,470,white)
txt(64,226,"The energy drops out of Im Q / t",22,ink,True)
txt(678,226,"One false orientation survives locally",22,ink,True)
def X(x):return 148+(x-15)*81
def Y(y):return 539-(y-1.54)*827
for i in range(6):
    x=X(15+i)
    y=Y(1.55+i*.06)
    txt(x,568,str(15+i),15,slate,anchor="mm")
    txt(110,y,"%.2f"%(1.55+i*.06),15,slate,anchor="rm")
    line(123,y,583,y,gray)
    line(x,271,x,544,gray)
ans=get("fit")
c=sum(ans["scale"])/(2*Z)
line(X(15),Y(2*c*(15+ans["h"])),X(20),Y(2*c*(20+ans["h"])),ink,2)
for i,row in enumerate([get("opening")["data"],get("transfer")["data"]]+[z["data"][:-1] for z in get("sealed")]):
    for j in range(0,len(row),2):
        v=row[j]
        if v["t"]:
            q=ratio(row[j:j+2])
            x,y=X(v["s"]),Y(float(q.imag.mid())/v["t"])
            col=teal if i in (0,2) else purple
            point(x,y,10,white)
            point(x,y,7,col)
txt(585,569,"x",15,slate)
for x,label,col in [(100,"Window 4",teal),(305,"Window 5",purple)]:
    point(x,613,6,col)
    txt(x+15,613,label,17,col,True)
txt(675,264,"Allowed scale relative to 1/(4\u03c0\u00b2), in parts per million",16,slate)
def B(u):return 831+(u+2.5)*107
for u in [-2,-1,0,1]:
    line(B(u),290,B(u),528,ink if u==0 else gray)
    txt(B(u),547,str(u),15,slate,anchor="mm")
a=get("absolute")
for i,(k,label,col,v) in enumerate([("scale","Training",ink,ans),("reverse","Reversed 5",orange,a),("four","Window 4",teal,a),("five","Window 5",purple,a)]):
    y=320+i*59
    txt(674,y,label,16,col,True)
    x1,x2=[B((e*4*pi*pi/Z-1)*1e6) for e in v[k]]
    line(x1,y,x2,y,col,6)
    for x in [x1,x2]:line(x,y-10,x,y+10,col,2)
txt(678,595,"The reversed interval barely touches the training range.",16,ink)
txt(678,622,"It misses the range measured on the other spectrum.",16,ink)
rect_(44,685,1211,78,ink)
txt(69,724,"3 / 3",25,white,True)
txt(153,724,"complex predictions",18,white)
txt(428,724,"2 / 2",25,white,True)
txt(514,724,"one-step tests",18,white)
txt(763,724,"16 / 16",25,white,True)
txt(885,724,"absolute normalization checks",18,white)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("SHIFT.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("SHIFT.png","xb") as f:
        f.write(out.getvalue())
