"""Reconstruct and plot the sign graph from the shuffled complex plane.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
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
image=Image.new("RGB",(2820,1740),bg)
pen=ImageDraw.Draw(image)
def txt(x,y,t,size=16,col=ink,bold=False,anchor="lm"):
    f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if bold else "")+".ttf",size*2)
    pen.text((x*2,y*2),t,fill=col,font=f,anchor=anchor)
def rect_(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def axis(x,y,u,v,c=gray):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2)


from math import exp,pi,sqrt
def dot(x,y,r,c):
    pen.ellipse((2*x-2*r,2*y-2*r,2*x+2*r,2*y+2*r),fill=c)

import math
groups=[]
for meta,p,g in zip(load("comparison"),load("clouds"),load("graphs"),strict=True):
    if meta["n"]==113:
        need(meta["success"],"labels")
        groups.append((g["candidates"][0],[complex(*w)/budget for w in p],g))
groups.sort(key=lambda t:t[0])
txt(48,45,"PRIMON     /     COMPLEX L-FUNCTIONS                                      LEVEL 113     /     CRITICAL LINE     /     s = 1 + i",15,teal,True)
txt(45,102,"Four independent signs leave a tesseract in two rows",37,ink,True)
txt(47,154,"Each prime rotates the same 16 choices around a shared center. Undoing the rotation reveals which points differ by one sign.",18,slate)
rect_(45,193,548,531,white)
rect_(611,193,752,531,white)
txt(68,230,"1    Measured complex values",21,ink,True)
txt(68,266,"Three unlabeled groups of 16 readings",16,slate)
txt(636,230,"2    Recovered sign changes",21,ink,True)
txt(636,266,"All three groups coincide after centering and rotating back",16,slate)
def X(x):return 315+(x-.7904)*207
def Y(y):return 480-(y-.301)*207
for x in (0,.5,1,1.5):
    axis(X(x),300,X(x),668)
    txt(X(x),687,f"{x:g}",13,slate,anchor="mm")
for y in (-.5,0,.5,1):
    axis(125,Y(y),501,Y(y))
    txt(113,Y(y),f"{y:g}",13,slate,anchor="rm")
txt(530,Y(0),"Re",13,slate,True)
txt(X(0)-9,302,"Im",13,slate,True,anchor="rm")
for j,(r,z,g) in enumerate(groups):
    col=[teal,purple,orange][j]
    dot(123+139*j,710,5,col)
    txt(136+139*j,710,f"r = {r}",14,col,True)
    c=sum(z)/len(z)
    u=complex(math.cos(math.log(r)),math.sin(math.log(r)))
    for t in z:
        dot(X(t.real),Y(t.imag),4.3,col)
dot(X(c.real),Y(c.imag),4,ink)
txt(X(c.real)+10,Y(c.imag),"center",13,slate)
z=[(t-c)*u for t in z]
points=[(987+373*w.real,487-339*w.imag) for w in z]
palette=["#B95021","#2259AE","#009486","#963D7E"]
for i,j in g["edges"]:
    k=(g["words"][i]^g["words"][j]).bit_length()-1
    x,y=points[i]
    b,a=points[j]
    if k==0:
        pen.line((2*x,2*y,2*b,2*a),fill=palette[k],width=5)
    else:
        # Curve parallel real-axis projections to show each edge separately.
        path=[]
        for m in range(81):
            t=m/80
            lift=(1 if y>487 else -1)*4*t*(1-t)*[0,22,53,78][k]
            path.append((2*((1-t)*x+t*b),2*((1-t)*y+t*a+lift)))
        pen.line(path,fill=palette[k],width=5)
for j,(x,y) in enumerate(points):
    dot(x,y,7,white)
    dot(x,y,5,ink)
    rect_(x-15,455,30,20,white)
    txt(x,465,format(g["words"][j]>>1,"03b"),12,ink,True,anchor="mm")
rect_(751,491,472,28,white)
txt(987,505,"Three real signs per column. A fourth sign switches rows.",15,slate,anchor="mm")
for i,name in enumerate(["Row flip","Real flip 1","Real flip 2","Real flip 3"]):
    rect_(686+154*i,698,20,4,palette[i])
    txt(716+154*i,700,name,14,slate)
rect_(45,746,1318,64,ink)
txt(69,778,"16 vertices",19,white,True)
txt(258,778,"32 recovered edges",19,white,True)
txt(568,778,"6 adaptive bits",19,white,True)
txt(820,778,"35 fixed bits",19,white,True)
txt(1057,778,"48 lift candidates",19,white,True)
txt(46,842,"Curves separate overlapping edges. The binary costs refer to a separate spatial test. Critical values use the common primitive completion.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("CUBE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("CUBE.png","wb") as f:
        f.write(out.getvalue())
