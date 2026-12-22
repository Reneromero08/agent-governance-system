"""Empirical conic, independent calibration and out-of-domain tests.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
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


def line(x,y,u,v,c,w=3):
    pen.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)

ft=load("forecast")["sets"]
rows=coeff(load("heard"))
grade=load("grade")
records=load("verified")
txt(52,41,"PRIMON     /     ANGULAR RECURRENCE                                    4 QUADRATIC FIELDS      \u2022      28 ANONYMOUS STREAMS",16,teal,True)
txt(49,100,"Three channels predict a fourth",44,ink,True)
txt(52,153,"The quadratic relation was selected before the reader received a field dictionary.",22,slate)
rect_(45,193,659,510,white)
rect_(723,193,641,510,white)
txt(70,228,"The recovered curve",24,ink,True)
txt(70,263,"Each mark uses one observed frequency in a matched triple.",16,slate)
X=lambda x:392+124*x
Y=lambda y:522-69*y
for x in range(-2,3):
    axis(X(x),Y(-1.15),X(x),Y(3.12))
    txt(X(x),627,str(x),15,slate,False,"mm")
for y in range(-1,4):
    axis(X(-2.08),Y(y),X(2.08),Y(y))
    txt(112,Y(y),str(y),15,slate,False,"rm")
txt(75,298,"C/A",16,ink,True)
txt(663,626,"B/A",16,ink,True,"mm")
for j in range(-200,200):
    a=j/100
    b=a+.01
    line(X(a),Y(a*a-1),X(b),Y(b*b-1),ink,2)
colors=[teal,purple,orange,"#2465AA"]
fields=[19,43,67,163]
for rec,meta in zip(ft,grade["truth"],strict=True):
    i,j,k=rec["order"]
    need(meta["ids"]==rec["order"],"groups")
    for q in map(int,rec["forecast"]):
        x=float((rows[j][q]/rows[i][q]).mid())
        y=float((rows[k][q]/rows[i][q]).mid())
        dot(X(x),Y(y),5,colors[fields.index(meta["d"])])
txt(391,353,"C/A = (B/A)\u00b2 \u2212 1",20,ink,True,"mm")
txt(391,388,"48 checks, some overlap",16,slate,False,"mm")
txt(72,668,"Discriminant",16,ink,True)
for i,d in enumerate(fields):
    x=239+110*i
    dot(x,668,6,colors[i])
    txt(x+16,668,"\u2212"+str(d),17,colors[i],True)
txt(752,229,"Two routes to the same eight groups",23,ink,True)
txt(752,264,"Equivalent groups count once, regardless of label order.",16,slate)
for i,(s,n,c) in enumerate([("Shared frequencies alone",grade["triples"],slate),("Critical phase alone",grade["phase_candidates"],purple),("Shared frequencies and phase",grade["joint"],teal),("Quadratic law on gas samples",len(ft),teal)]):
    y=316+i*54
    txt(751,y,s,16,ink,True)
    rect_(1044,y-9,221,18,"#F1F3F3")
    rect_(1044,y-9,221*n/140,18,c)
    txt(1325,y,str(n),19,c,True,"rm")
axis(751,519,1333,519)
txt(752,553,"A separate reader used only three numbers",21,ink,True)
txt(752,594,"One real gas value at 12 and two critical directions",17,slate)
txt(752,623,"at heights \u00bc and \u00bd identified all 28 field and index",17,slate)
txt(752,652,"triples under a supplied common reflection law.",17,slate)
rect_(45,725,1319,110,ink)
for i,(a,b) in enumerate([("CONSERVED AREA","48 / 48 coefficients"),("WITHHELD RATIOS","24 / 24 predictions"),("REPEAT THE THIRD","0 / 24 predictions")]):
    x=73+426*i
    txt(x,757,a,15,"#9BE3D6",True)
    txt(x,797,b,23,white,True)
out=BytesIO()
image.save(out,format="PNG")
if "--check" in sys.argv:
    need(Path("ANGLES.png").read_bytes()==out.getvalue(),"chart")
else:
    with open("ANGLES.png","xb") as f:
        f.write(out.getvalue())
