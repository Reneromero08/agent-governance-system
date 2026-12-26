"""Visualize the conditional information bound and the recovered level.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import *
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
im=Image.new("RGB",(2820,1750),"#F7F7F3")
pen=ImageDraw.Draw(im)
ink="#122F45"
muted="#486174"
colors=["#116D71","#AE4420","#6345A6"]
line="#DFE8E9"
@lru_cache(None)
def font(n,b):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans"+("-Bold" if b else "")+".ttf",2*n)
def txt(x,y,s,n=16,c=ink,b=False,a="lm"):
    pen.text((x*2,y*2),str(s),font=font(n,b),fill=c,anchor=a)
def rect(x,y,w,h,c):
    pen.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def dot(x,y,w,c):
    pen.ellipse(((x-w)*2,(y-w)*2,(x+w)*2,(y+w)*2),fill=c)
colors.append("#1C65A4")
e=load("evidence")
r=load("identified")
P=load("questions")["chosen"]
txt(44,42,"PRIMON    /    OUTSIDE THE INVENTORY",16,colors[0],True)
txt(1364,42,"WEIGHT ONE    /    DISCRIMINANT  \u221212,451",16,muted,True,"rm")
txt(42,100,"What does one more reading tell us?",44,ink,True)
txt(44,152,"The same 4,096 coefficients fit the original wave and a constructed family at a much larger level. These questions have different costs.",18,muted)
for x in (44,716):
    rect(x,193,650,468,"white")
txt(70,232,"Which rival is it?",26,ink,True)
txt(70,276,"Unresolved bits in the 4,416-digit level family",17,muted)
txt(742,232,"Is it the original wave?",26,ink,True)
txt(742,276,"Level allowed by one off-line magnitude and the prefix",17,muted)
for j in (0,40,80,120,163):
    y=568-j*1.36
    rect(137,y,510,1,line)
    txt(122,y,j,15,muted,False,"rm")
    x=137+510*j/163
    txt(x,595,j,15,muted,False,"mm")
    rect(x,346,1,222,line)
rect(137,343,510,5,colors[1])
txt(645,320,"Magnitudes alone",17,colors[1],True,"rm")
for j in range(len(P)+1):
    dot(137+510*j/163,568-1.36*(e["signed_questions"]-j),3,colors[0])
txt(380,498,"Signed coefficients",17,colors[0],True,"rm")
txt(392,631,"Independent questions answered",16,muted,True,"mm")
a,b=r["level_range_display"]
X=lambda x:1040+(x-r["level"])*232
rect(782,459,516,2,ink)
rect(X(a),432,X(b)-X(a),56,"#C7EAE1")
rect(X(a),432,2,56,colors[0])
rect(X(b),432,2,56,colors[0])
for v in range(r["level"]-1,r["level"]+2):
    dot(X(v),460,9,colors[0] if v==r["level"] else muted)
    txt(X(v),515,format(v,",d"),18,ink,True,"mm")
txt(X(a),405,format(a,",.3f"),16,colors[0],True,"mm")
txt(X(b),405,format(b,",.3f"),16,colors[0],True,"mm")
txt(1040,352,"Only one integer fits",23,colors[0],True,"mm")
txt(1040,581,"|L(\u22122.5 + 1.25i)|   with   \u00b10.01% tolerance",18,ink,True,"mm")
txt(1040,619,"The character then follows from indices 2, 3, 4 and 9.",16,muted,False,"mm")
rect(44,696,1322,97,ink)
txt(69,727,"Within the original level, agreement through index 1,037 proves equality by the Sturm bound.",21,"white",True)
txt(69,765,"In the larger family, every absolute coefficient agrees forever. The signs identify the wave.",18,"#B5ECDD")
txt(44,838,"The inference assumes a normalized primitive weight-one cusp form. The extra magnitude comes from the original spatial wave.",16,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("OUTSIDE.png").read_bytes(),"plot drift")
else:
    with open("OUTSIDE.png","xb") as f:
        f.write(out.getvalue())
