"""The interval inventory on the critical line.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from read import *
from flint import acb as C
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

def stroke(x1,y1,x2,y2,c=line,w=1):
    pen.line((2*x1,2*y1,2*x2,2*y2),fill=c,width=2*w)

records=load("confirmed")
teal,orange,purple=colors
txt(49,42,"PRIMON    /    A COMPLETE SHORT INTERVAL",17,teal,True)
txt(1360,42,"110 WAVES    /    8 PRIME LEVELS",16,muted,True,"rm")
txt(46,102,"Where the restored waves vanish",41,ink,True)
txt(48,153,"Each mark is one simple zero on the line s = 1 + it. The count includes each embedding of a form.",20,muted)
for x,v in [(75,"Level"),(182,"Waves"),(305,"At t = 0")]:
    txt(x,219,v,17,ink,True,"mm")
txt(442,219,"Positive heights through 1.25",17,ink,True)
def xx(t):
    return 448+680*t
for i,b in enumerate(records):
    y=275+55*i
    rect(43,y-25,1320,53,("white" if not i%2 else "#EAF0F2"))
    txt(75,y,b["N"],19,ink,True,"mm")
    txt(182,y,len(b["rows"]),19,muted,False,"mm")
    cnt=sum(r["sign"]==-1 for r in b["rows"])
    txt(256,y,cnt,19,purple,True)
    for j in range(cnt):
        dot(289+16*j,y,5,purple)
    stroke(xx(0),y,xx(1.25),y,"#CCDADD",1)
    for j in range(6):
        stroke(xx(j/4),y-19,xx(j/4),y+20,line)
    for row in b["rows"]:
        for item in row["brackets"]:
            h=float((Q(item["lo"])+Q(item["hi"]))/2)
            x=xx(h)
            shift=10 if b["N"]==191 and row["index"]==8 else (-10 if b["N"]==191 and row["index"]==1 else 0)
            stroke(x,y,x,y+shift,muted)
            dot(x,y+shift,9,"white")
            dot(x,y+shift,7,orange if row["flip"] else teal)
for j in range(6):
    txt(xx(j/4),710,f"{j/4:.2f}",16,muted,False,"mm")
for x,c,v in [(52,purple,"30 central zeros"),(367,teal,"5 with the same endpoint sign"),(860,orange,"9 with the wrong sign if evens are lost")]:
    dot(x+6,762,7,c)
    txt(x+24,762,v,17,c,True)
rect(0,812,1410,64,ink)
txt(48,844,"The control drops even terms from the upper integral. The sign comparison is at t = 1.25 after completion.",18,"white")
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("ZEROS.png").read_bytes(),"plot drift")
else:
    with open("ZEROS.png","xb") as f:
        f.write(out.getvalue())
