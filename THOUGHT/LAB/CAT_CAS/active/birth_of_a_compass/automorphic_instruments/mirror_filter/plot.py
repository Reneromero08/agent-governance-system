"""Actual critical values and the effect of completion.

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
s=C(1,"1.25")
pts=[]
for b,t in zip(load("critical"),load("forecast"),strict=True):
    u=(-s*(2*R.pi()/R(b["N"]).sqrt()).log()).exp()*s.gamma()
    u=u/abs(u)
    for row,truth in zip(b["rows"],t["series"],strict=True):
        z=C(*map(R,row["value"]))
        pts.append((z,z*u,truth["sign"]))
txt(48,42,"PRIMON    /    CRITICAL LINE",17,colors[0],True)
txt(1362,42,"110 WAVES    /    8 PRIME LEVELS",16,muted,True,"rm")
txt(46,103,"The missing prime and the two directions of reflection",41,ink,True)
txt(48,154,"The input omitted every even index. Each dot shows a restored L-value at s = 1 + 1.25i.",21,muted)
for k,left in enumerate([44,720]):
    rect(left,194,646,502,"white")
    txt(left+28,231,["Before phase alignment","After phase alignment"][k],24,ink,True)
    txt(left+28,268,["Level changes the direction of the two axes.","The completion rotates each level onto the same axes."][k],16,muted)
    scale=86
    x0=left+[224,211][k]
    y0=[465,623][k]
    for u in range(-4,6):
        x=x0+scale*u
        y=y0-scale*u
        if left+32<x<left+613:
            stroke(x,298,x,669,muted if not u else line)
            txt(x,682,u,13,muted,False,"mm")
        if 298<y<670:
            stroke(left+32,y,left+615,y,muted if not u else line)
            if u: txt(left+20,y,u,13,muted,False,"mm")
    for pt in pts:
        z=pt[k]
        x=x0+scale*float(z.real)
        y=y0-scale*float(z.imag)
        need(left+20<x<left+620 and 285<y<675,"chart scale")
        dot(x,y,5,"white")
        dot(x,y,3.9,colors[int(pt[2]<0)])
    txt(left+608,y0-16,"Re",14,muted,True,"rm")
    txt(x0-10,308,"Im",14,muted,True,"rm")
for i,(x,label) in enumerate([(53,"80 positive signs"),(360,"30 negative signs")]):
    dot(x+5,739,7,colors[i])
    txt(x+25,739,label,19,colors[i],True)
txt(747,739,"All 30 forced central zeros have nonzero derivative.",19,ink,True)
txt(48,782,"The sign predicts the axis. Independent integration checks the position along it, including the contribution from prime 2.",18,muted)
rect(0,816,1410,60,ink)
txt(48,846,"Weight 2     /     Same scale on both plots     /     Rotation uses only the phase of the gamma and level factors.",17,"white")
out=BytesIO()
im.save(out,format="PNG")
if "--check" in sys.argv:
    need(out.getvalue()==Path("AXES.png").read_bytes(),"plot drift")
else:
    with open("AXES.png","xb") as f:
        f.write(out.getvalue())
