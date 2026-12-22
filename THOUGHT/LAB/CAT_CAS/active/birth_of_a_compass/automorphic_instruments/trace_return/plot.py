"""Show independent central-value counts and the sign-blind norm.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from common import *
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


from math import exp,pi,sqrt
def dot(x,y,r,c):
    pen.ellipse((2*x-2*r,2*y-2*r,2*x+2*r,2*y+2*r),fill=c)
rows=sorted(zip(load("grade"),load("sealed"),load("packet"),load("winding")),key=lambda t:t[0]["N"])
txt(42,44,"PRIMON     /     INFINITE L-FUNCTIONS                                     NINE PRIME LEVELS     +     TWO INDEPENDENT PATH TESTS",14,teal,True)
txt(42,99,"The average cancels. The length still gives the level.",35,ink,True)
txt(44,150,"At level 37, opposite signs erase the first reflected coefficient. The full trace metric preserves both contributions.",18,slate)
for x in (42,664):
    rect_(x,187,594,470,white)
txt(65,224,"1    One spatial reading per channel",21,ink,True)
txt(65,258,"Length at height 1/60, scaled to the first mode",16,slate)
txt(688,224,"2    Which L-functions vanish at s = 1?",20,ink,True)
txt(688,258,"Predicted signs checked against winding paths",16,slate)
dot(717,298,7,orange)
txt(732,298,"Zero",15,slate)
dot(822,298,7,teal)
txt(837,298,"Nonzero",15,slate)
txt(1134,298,"Level",15,slate,True,anchor="mm")
for v in (0,.25,.5,.75,1):
    y=586-v*262
    axis(111,y,611,y)
    txt(98,y,f"{v:g}",14,slate,anchor="rm")
for k,(g,r,p,w) in enumerate(rows):
    n=g["N"]
    m=dict(zip(combinations_with_replacement(U,2),map(Q,p["pair"])))
    R=Mat([[m[tuple(sorted([i,j]))] for j in r["B"]] for i in r["B"]]).inv()
    b=Mat([[Q(p["low"][i-1],Z)] for i in r["B"]])
    length=sqrt(float(arb((b.transpose()*R*b)[0,0])))
    unit=3600/n*exp(-120*pi/n)
    x=137+k*56
    y1=586-262*length/unit
    y2=586-262*abs(p["low"][0]/Z)/unit
    axis(x,y1,x,y2)
    dot(x,y1,6,purple)
    dot(x,y2,6,orange)
    txt(x,616,str(n),15,ink,True,anchor="mm")
    y=338+k*34.8
    for j in range(w["dim"]):
        dot(720+j*48,y,10,orange if j<w["zero"] else teal)
    txt(1134,y,str(n),16,ink,True,anchor="mm")
    txt(1218,y,str(w["zero"])+"/"+str(w["dim"]),15,slate,anchor="rm")
dot(144,296,6,purple)
txt(158,296,"Trace length",15,slate)
dot(329,296,6,orange)
txt(343,296,"Absolute average",15,slate)
rect_(42,679,1216,68,ink)
txt(65,713,"9 / 9 levels",19,white,True)
txt(274,713,"54 / 54 prime products",19,white,True)
txt(600,713,"12 central zeros",19,white,True)
txt(888,713,"34 nonzero central values",19,white,True)
txt(42,779,"The first-mode scale uses the true level for display only. Each dot at right counts one eigenform including field embeddings.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("RETURN.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("RETURN.png","xb") as f:
        f.write(out.getvalue())
