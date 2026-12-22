"""Render error thresholds and the critical phase exceptions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
from instrument import *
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

data=load("result")
run=load("challenge")
gas=float(R(data["gas"]["radius"]).mid())*1e6
line=min(float(R(row[0]).mid()) for row in data["line"]["radii"][1])*1e6
txt(47,43,"PRIMON     /     FINITE PRECISION                                            COMPLEX L-VALUES     /     LEVEL ONE",16,teal,True)
txt(45,99,"Seven readings, then one question chosen from seven",37,ink,True)
txt(46,151,"Identify the weight of a complex mixture. Each error is measured against the largest of the seven initial readings.",19,slate)
rect_(45,192,682,505,white)
rect_(747,192,618,505,white)
txt(70,230,"How much error can the last call tolerate?",21,ink,True)
txt(70,268,"Worst case over weights 84, 88 and 94",17,slate)
def pos(v):
    return 94+(math.log10(v)+1)*96
for i in range(-1,6):
    x=pos(10**i)
    axis(x,317,x,481)
    txt(x,500,format(10**i,",g"),14,slate,False,"mm")
for v,t,y,c in [(gas,"Gas only",345,orange),(line,"Critical reflection",433,teal)]:
    axis(pos(.1),y,pos(v),y,c)
    dot(pos(v),y,7,c)
    txt(94,y-25,t,17,ink,True)
    txt(pos(v)+14,y+2,format(v,",.3f") if v<1 else format(v,",.0f"),17,c,True)
txt(386,538,"Parts per million   /   logarithmic scale",15,slate,False,"mm")
txt(72,594,"At 0.475 ppm one gas transcript blocks all seven options.",16,ink)
txt(72,628,"Frequency",16,slate)
txt(72,662,"Tied pair",16,slate)
for i,r in enumerate(run["ties"]):
    x=210+i*75
    a,b=r["weights"]
    txt(x,628,str(r["t"]),16,ink,True,"mm")
    txt(x,662,str(a)+"/"+str(b),15,orange,True,"mm")
txt(772,230,"A blind spot in the reflection phase",21,ink,True)
txt(772,268,"A pair collides when the phase gap falls to zero.",17,slate)
for x0,t0,y in [(7,4,349),(97,56,538)]:
    need(x0*x0-3*t0*t0==1,"Pell")
    txt(776,y-31,"Weights "+str(2*x0-2)+" and "+str(2*x0+4),17,ink,True)
    txt(1120,y-31,"t = "+str(t0),17,orange,True)
    def xy(t):
        r=math.prod(complex(n,t) for n in range(x0-1,x0+2))
        return (790+530*t/(2*t0),y+98-86*abs(r.real)/abs(r))
    axis(790,y+98,1320,y+98)
    pts=[xy(i*t0/170) for i in range(341)]
    pen.line([(2*x,2*b) for x,b in pts],fill=purple,width=6)
    axis(1055,y,1055,y+98,orange)
    dot(1055,y+98,6,orange)
    for x,t in [(790,0),(1055,t0),(1320,2*t0)]:
        txt(x,y+119,str(t),14,slate,False,"mm")
txt(1106,678,"Frequency t",14,slate,False,"mm")
rect_(45,721,1320,83,ink)
txt(69,761,"The phase can tie while the whole wave remains distinguishable.",22,white,True)
txt(1099,760,"(k/2 + 1)\u00b2 \u2212 3t\u00b2 = 1",21,white,True)
txt(46,839,"Right panels show half the distance between unit phase ratios. The second pair follows from the Pell recurrence outside the tested weights.",15,slate)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("CHOICE.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("CHOICE.png","xb") as f:
        f.write(out.getvalue())
