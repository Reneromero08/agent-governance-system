"""Two interval-compatible local responses and all remaining integer witnesses.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
from grade import *
from functools import lru_cache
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

teal,rust,violet,blue=colors
txt(44,42,"PRIMON    /    A CLOCK WITHOUT A PRIME LIST",16,teal,True)
txt(1364,42,"TWO PICARD WINDOWS    /    16 SITES",16,muted,True,"rm")
txt(42,100,"When can 31 look like 29?",44,ink,True)
txt(44,151,"A different quadratic at 31 fits every released phase interval. A restriction on Gaussian norms rules it out.",20,muted)
rect(44,188,753,484,"white")
rect(818,188,546,484,"white")
txt(68,222,"One channel, two compatible responses",22,ink,True)
txt(68,260,"Line angle in degrees",16,muted)
for x,q,col in [(531,29,teal),(620,31,rust)]:
    dot(x,260,6,col)
    txt(x+15,260,q,17,col,True)
i=6
row=load("blind")[i]
case=next(p[3][0] for p in load("proposals") if p[:3]==[i,0,31])
a,b,c,d=[R(n)/10**13 for n in case]
actual=next(v for v in reference(1) if v[0]==29)
def Y(deg):
    return 453-deg*13
for deg in [-10,-5,0,5,10]:
    txt(99,Y(deg),str(deg),14,muted,False,"rm")
    rect(109,Y(deg),648,1,line if deg else "#98ABBA")
for j,(mid,rad) in enumerate(row):
    x=121+41*j
    v=180*(mid if 2*mid<U else mid-U)/U
    m=180*rad/U
    need(abs(v)+m<12,"chart")
    rect(x-11,Y(v+m),22,max(2,Y(v-m)-Y(v+m)),"#D0DCE3")
    for (q,u,w),color,dx in [(actual,teal,-4),((31,C(a,b),C(c,d)),rust,4)]:
        z=C(0,-R(q).log()*7*(2*j-15)/40).exp()
        angle=float((1+u*z+w*z*z).arg().mid()/R.pi())*180
        dot(x+dx,Y(angle),4,color)
    txt(x,612,str(j+1),14,muted,False,"mm")
txt(420,648,"Clock position   /   gray bars show the released uncertainty",16,muted,False,"mm")
txt(844,222,"All three ambiguous channels",22,ink,True)
txt(844,260,"Candidate norm after the interval proof",16,muted)
out=load("rivals")
for j,k in enumerate([6,10,7]):
    y=349+j*100
    a=next(t["q"] for t in load("grade") if t["row"]==k)
    txt(846,y,"Row "+str(k),16,ink,True)
    wrong={t["q"] for t in out if t["row"]==k and not t["control"] and t["status"]=="witness"}
    for delta in range(-3,4):
        x=962+(delta+3)*58
        q=a+delta
        col=teal if not delta else rust if q in wrong else "#F2F5F6"
        rect(x-24,y-24,48,48,col)
        txt(x,y,str(q),17,"white" if col in (teal,rust) else "#8EA1AC",True,"mm")
        if j==0:
            txt(x,y-45,format(delta,"+d") if delta else "0",14,muted,False,"mm")
    need(all(abs(q-a)<4 for q in wrong),"range")
txt(846,613,"Every rival is within three of the true norm.",17,ink,True)
txt(846,645,"Distinct odd Gaussian norms are at least four apart.",16,teal,True)
rect(44,702,1320,108,ink)
for x,n,s in [(69,"15 / 20","Unique on the first pass"),(487,"17 / 20","After proving which rivals fit"),(905,"20 / 20","With the Gaussian restriction")]:
    txt(x,740,n,29,"#AEE7E3",True)
    txt(x,781,s,18,"white")
txt(44,846,"The last two checks are retrospective. Orange marks local alternatives. They have no established global automorphic realization.",16,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("CLOCK.png").read_bytes(),"plot drift")
else:
    with open("CLOCK.png","xb") as f:
        f.write(out.getvalue())
