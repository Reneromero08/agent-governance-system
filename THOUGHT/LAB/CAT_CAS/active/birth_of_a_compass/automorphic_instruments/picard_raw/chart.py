"""Compare two gas mixtures on the two prime geometries.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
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

floor=get("floors")["rows"]
key=get("secret")
extra={a["index"]:a["extra"] for a in get("split")["answers"]}
proof={a["index"]:a["gaps"] for a in get("residual")["rows"]}
triple,quartet=[key["ids"].index(case) for case in [7,9]]
txt(50,43,"PRIMON     /     PICARD SPECTRUM                                         RAW COMPLEX GAS     /     9,601 VALUES PER TAPE",15,teal,True)
txt(48,104,"Prime 2 hides a fourth wave. Prime 5 exposes it.",38,ink,True)
txt(50,156,"Moving part of one weight to its reflected partner leaves every power of 2 unchanged.",21,slate)
for x,c,t in [(53,teal,"Three waves"),(255,purple,"Four waves")]:
    point(x+7,207,7,c)
    txt(x+25,208,t,17,ink,True)
txt(505,208,"Bars show enclosing intervals. Dots mark their centers.",16,slate)
for x,title,which,coords,lo,hi in [(50,"Powers of 2   /   real part",[1,2,4,8,16],0,-.6,1.1),
                                    (670,"Split prime   /   imaginary part",[5,10,20,25],1,-1.4,1.4)]:
    txt(x,270,title,22,ink,True)
    def axis(v):
        return x+65+475*(v-lo)/(hi-lo)
    ticks=[-.5,0,.5,1] if coords==0 else [-1,-.5,0,.5,1]
    for v in ticks:
        rect_(axis(v),306,1,229,slate if v==0 else gray)
        txt(axis(v),555,f"{v:g}",15,slate,False,"mm")
    for j,m in enumerate(which):
        y=327+j*(46 if coords==0 else 59)
        txt(x+32,y,str(m),17,slate,True,"rm")
        for k,(idx,col) in enumerate([(triple,teal),(quartet,purple)]):
            yy=y+8*(2*k-1)
            z=(floor[idx]["shells"]+extra[idx])[(targets+[10,20,25]).index(m)]
            a,b=[axis(v/Z) for v in z[coords]]
            rect_(a,yy-2,b-a,4,col)
            point((a+b)/2,yy,5,col)
rect_(46,598,1208,136,ink)
txt(69,628,"If every wave shares one of six angular orders, which orders could still fit at most three components?",17,white,True)
for j,(idx,name) in enumerate([(triple,"Three-wave tape"),(quartet,"Four-wave tape")]):
    y=669+37*j
    txt(70,y,name,16,white)
    for h,(n,gap) in enumerate(proof[idx].items()):
        x=300+h*76
        rect_(x,y-15,62,29,slate if gap else [teal,purple][j])
        txt(x+31,y,n if not gap else "\xd7",16,white if not gap else gray,True,"mm")
txt(810,669,"No shared order survives.",18,white,True)
txt(810,706,"The actual order was 16.",17,white)
txt(50,770,"A surviving order passes a necessary test. It does not establish the existence of an alternative wave.",16,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("RAW.png").read_bytes()==out.getvalue(),"chart drift")
else:
    with open("RAW.png","xb") as f:
        f.write(out.getvalue())
