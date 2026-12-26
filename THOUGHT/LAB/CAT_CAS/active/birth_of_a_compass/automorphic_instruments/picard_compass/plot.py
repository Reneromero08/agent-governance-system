"""Plot the same sixteen anonymous site IDs before and after frame recovery.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from core import *
from functools import lru_cache
from math import pi,sin,cos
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
txt(44,42,"PRIMON    /    PICARD    +    PHASE GEOMETRY",16,colors[0],True)
txt(1364,42,"FIRST PANEL    /    CENTER  0",16,muted,True,"rm")
txt(42,100,"Can a wave reveal how it was measured?",44,ink,True)
txt(44,153,"Each number names the same site in both views. Each color joins sites that repeat a direction in two channels.",19,muted)
fit=load("inferred0")["winners"][0]
graph=load("graph0")["systems"][0]
abl=load("ablation")
res=load("results")["panels"]
for panel in (0,1):
    cx=365+674*panel
    rect(cx-322,190,644,466,"white")
    txt(cx,226,["Sixteen sites in scrambled order","Four commuting directions"][panel],23,ink,True,"mm")
    def xy(i):
        n=fit["codes"][i]
        if not panel:
            theta=i*pi/8-pi/2
            return (cx+190*cos(theta),446+156*sin(theta))
        u,v,r,s=[1 if n>>k&1 else -1 for k in range(4)]
        return (cx+(1+.31*s)*(136*u+46*r),447+(1+.31*s)*(86*v-33*r))
    for group,perm in zip(graph["groups"],graph["commuting"][0]["shifts"],strict=True):
        axis=fit["channels"][group[0]]["ideal"]//2
        for i,j in enumerate(perm):
            if i<j:
                a,b=xy(i)
                x,y=xy(j)
                pen.line((2*a,2*b,2*x,2*y),fill=colors[axis],width=6)
    for i in range(16):
        x,y=xy(i)
        dot(x,y,16,"white")
        dot(x,y,13,ink)
        txt(x,y-1,i,12,"white",True,"mm")
for j,p in enumerate([5,13,17,29]):
    x=455+172*j
    rect(x,683,30,5,colors[j])
    txt(x+42,685,"Norm "+str(p),16,colors[j],True)
txt(44,685,"AFTER ARITHMETIC CALIBRATION",16,muted,True)
rect(43,719,1320,104,ink)
for k,(x,title,subtitle) in enumerate([
        (68,"144 and 24","Possible independent pairings"),
        (418,"1 per panel","Commuting solution"),
        (714,"384 \u2192 1","Frames after calibration"),
        (1023,"27 / 27","New directions consistent")]):
    txt(x,753,title,27,"#AEE7E3",True)
    txt(x,794,subtitle,16,"white")
need([sum(a["by_distinct"].values()) for a in abl]==[144,24],"alternatives")
need(all(a["commuting"]=={"4":1} for a in abl),"unique")
need(all(d["positions"]==d["overlapping"]==27 for d in res),"test")
txt(44,850,"One occupied Picard window. Both panels forecast the same three new heights. The experimental grid was constructed from prime periods.",15,muted)
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("COMPASS.png").read_bytes(),"plot drift")
else:
    with open("COMPASS.png","xb") as f:
        f.write(out.getvalue())
