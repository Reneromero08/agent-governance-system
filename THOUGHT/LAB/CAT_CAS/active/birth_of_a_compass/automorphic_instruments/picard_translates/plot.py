"""Measured phase boxes vs. positive eigenlines.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single-channel Picard direction from spatial translation and modular inversion
OFF-FRAME: occupied full-level Gaussian waves, registered order four, bounded degree and frequency search
"""
from base_t import *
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

data=get("grade")[0]
check=get("audit")
colors=[teal,purple,orange]
def dot(x,y,r,c):
    pen.ellipse((2*x-2*r,2*y-2*r,2*x+2*r,2*y+2*r),fill=c)
txt(45,42,"PRIMON    /    PICARD WAVES                                      SPATIAL TEST    +    CRITICAL PHASE",14,teal,True)
txt(44,96,"The missing prime turns. The wave keeps its direction.",35,ink,True)
txt(45,146,"Seven occupied windows. Three pairs of Gaussian primes. Each color marks one norm.",19,slate)
for j,n in enumerate((5,13,17)):
    dot(994+90*j,146,6,colors[j])
    txt(1008+90*j,146,str(n),17,colors[j],True)
for x in (45,660):
    rect_(x,183,596,476,white)
txt(69,219,"1   Which prime was removed?",21,ink,True)
txt(69,253,"Free complex fit, scaled quadratic term qB",16,slate)
txt(684,219,"2   What stays fixed across primes?",21,ink,True)
txt(684,253,"Positive eigenvector slope in the even / odd basis",16,slate)
def X(x):
    return 344+208*x
def Y(y):
    return 452-123*y
for i in (-1,0,1):
    axis(X(i),286,X(i),615)
    axis(X(-1.14),Y(i),X(1.14),Y(i))
    txt(X(i),634,str(i),14,slate,anchor="mm")
    txt(89,Y(i),str(i),14,slate,anchor="mm")
txt(610,Y(0),"Re",13,slate,anchor="mm")
txt(X(0)+8,285,"Im",13,slate)
for row in data:
    (a,b),(l,r)=row["center"]
    col=colors[row["j"]//2]
    pen.rectangle((2*X(a/Z),2*Y(r/Z),2*X(b/Z),2*Y(l/Z)),outline=col,width=2)
    dot(X((a+b)/2/Z),Y((l+r)/2/Z),2,col)
def xx(x):
    return 752+376*(x-.3)
for x in (.4,.6,.8,1.,1.2,1.4):
    axis(xx(x),285,xx(x),615)
    txt(xx(x),635,str(x),14,slate,anchor="mm")
for i,row in enumerate(check["blocks"]):
    y=309+i*47
    txt(687,y,f"W{i+1}",15,ink,True)
    axis(742,y,1220,y)
    for j,h in enumerate(row):
        l,r=h["lines"][1]
        a,b=xx(l/Z),xx(r/Z)
        v=y+10*(j-1)
        pen.line((2*a,2*v,2*b,2*v),fill=colors[j],width=5)
        dot((a+b)/2,v,3.6,colors[j])
rect_(45,680,1211,68,ink)
txt(65,714,"42 / 42 orientations",18,white,True)
txt(313,714,"16 / 42 tight determinants",18,white,True)
txt(633,714,"21 / 21 matched overlaps",18,white,True)
txt(934,714,"7 / 126 crossed overlaps",18,white,True)
txt(45,778,"Boxes and bars show outer bounds. Dots mark midpoints. Tight means full complex error at most 0.03. The panels use different access.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("CHART.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("CHART.png","xb") as f:
        f.write(out.getvalue())
