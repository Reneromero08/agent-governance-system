"""Draw only the sealed observations, forecasts, direct grade and projection ranks.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from fractions import Fraction
from flint import arb,acb,ctx
def need(ok,msg):
    if not ok:
        raise ValueError(msg)
def get(name):
    return json.loads(Path(name+".json").read_text())
def record(name,x):
    if "--check" in sys.argv:
        need(x==get(name),"drift "+name)
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
ctx.prec,ctx.threads=448,1

Z=10**16
ctx.prec=160
def box(v):
    def ceil(x):
        return int((x*Z).upper().ceil().unique_fmpz())
    return [-ceil(-v),ceil(v)]
def unpack(z):
    return arb(z[0]).union(arb(z[1]))/Z
def rect(v):
    return [box(v.real),box(v.imag)]
def unrect(z):
    return acb(*map(unpack,z))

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
def mid(z):
    return sum(z)/(2*Z)
packet=get("packet")
prediction=get("predictions")["point"]
grade=get("results")
space=get("spatial_results")
txt(46,38,"PRIMON    /    GAUSSIAN PICARD SPECTRUM                                        ANGULAR ORDER 4",15,teal,True)
txt(44,88,"One angular channel separates four waves",43,ink,True)
txt(46,139,"Two certified energies, each with two reflected branches. The reader saw 20 complex shell intervals.",20,slate)
rect_(44,172,1212,2,gray)
txt(45,212,"01    Count the components",23,ink,True)
txt(45,249,"Each cell uses the shell at row \u00d7 column.",16,slate)
for j,y in enumerate([1,9,13,17]):
    txt(149+94*j,286,str(y),16,slate,True,"mm")
for i,x in enumerate([1,2,5,10]):
    txt(80,329+51*i,str(x),16,slate,True,"rm")
    for j,y in enumerate([1,9,13,17]):
        size=hypot(*map(mid,packet[str(x*y)]))
        t=size/1.9
        color=tuple(int(a*(1-t)+b*t) for a,b in zip([226,241,239],[0,84,91]))
        rect_(103+j*94,305+51*i,90,47,color)
        txt(148+j*94,329+51*i,f"{size:.3f}",16,white if size>1 else ink,True,"mm")
txt(46,540,"Cells show magnitude. Rank uses complex phase.",15,slate)
txt(46,579,f"Rank 4     |det| > {grade['det_lower']//10**12/10000:.4f}",22,teal,True)
txt(46,612,"Each pure Hecke wave contributes at most rank 1.",16,ink)
rect_(544,199,2,422,gray)
txt(582,212,"02    Recover each branch",23,ink,True)
txt(582,249,"Mixing weights and three signed prime traces",16,slate)
for j,key in enumerate(["00","01","10","11"]):
    x=756+j*136
    col=teal if j<2 else purple
    if j%2==0:
        txt(x+68,287,["r \u2248 64.53829","r \u2248 64.45548"][j//2],17,col,True,"mm")
        rect_(x-62,305,258,3,col)
    txt(x,325,["Branch +","Branch \u2212"][j%2],15,col,True,"mm")
    w=mid(prediction["weight"+key])
    rect_(x-49,367-25*w/.5,98,25*w/.5,col)
    txt(x,393,f"{100*w:.2f}%",17,ink,True,"mm")
    for k in range(3):
        val=mid(prediction["prime"+key+str(k)])
        y=447+62*k
        rect_(x-52,y-15,104,2,gray)
        rect_(x+min(0,25*val),y-18,abs(25*val),8,col)
        rect_(x-1,y-21,2,15,ink)
        txt(x,y+7,f"{val:+.3f}",16,ink,False,"mm")
for j,name in enumerate(["2 + i","3 + 2i","4 + i"]):
    txt(583,447+62*j,name,17,ink,True)
txt(583,393,"Weight",16,slate,True)
txt(583,612,"At order 0, the reflected branches sound identical.",16,ink)
rect_(44,649,1212,2,gray)
txt(46,687,"Withheld norms    169, 221, 289",20,ink,True)
txt(46,727,f"{space['scores']['point']}/40 spatial point forecasts within 0.03",19,teal,True)
txt(651,727,f"{space['scores']['propagated']}/40 passed with full uncertainty",19,orange,True)
txt(46,772,"One designed mixture. Rank supplies a lower bound. Recovering the weights assumes two reflection pairs.",16,slate)
buf=BytesIO()
image.save(buf,"PNG")
if "--check" in sys.argv:
    need(Path("FOUR.png").read_bytes()==buf.getvalue(),"chart")
else:
    with open("FOUR.png","xb") as f:
        f.write(buf.getvalue())
